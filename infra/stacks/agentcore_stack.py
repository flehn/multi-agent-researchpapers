from __future__ import annotations

from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_bedrockagentcore as bedrockagentcore
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_events as events
from aws_cdk import aws_events_targets as events_targets
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_lambda_event_sources as lambda_event_sources
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_secretsmanager as secretsmanager
from aws_cdk import aws_sqs as sqs
from config import PlatformConfig
from constructs import Construct

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DOCKER_CONTEXT = REPO_ROOT / "backend"
WORKER_CODE_DIR = REPO_ROOT / "backend" / "worker"


class AgentCoreStack(Stack):
    """Amazon Bedrock AgentCore Runtime hosting the Strands Paper Q&A agent."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: PlatformConfig,
        vpc: ec2.IVpc,
        agentcore_sg: ec2.ISecurityGroup,
        sessions_table: dynamodb.ITable,
        agent_storage_table_name: str,
        agent_storage_table_arn: str,
        papers_bucket: s3.IBucket,
        oidc_discovery_url: str,
        allowed_client_ids: list[str],
        ingestion_queue: sqs.IQueue | None = None,
        reference_crawl_queue: sqs.IQueue | None = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        if config.agent_image_uri:
            container_uri = config.agent_image_uri
        else:
            self.agent_image = ecr_assets.DockerImageAsset(
                self,
                "AgentContainerImage",
                directory=str(BACKEND_DOCKER_CONTEXT),
                file="agent/Dockerfile",
                platform=ecr_assets.Platform.LINUX_ARM64,
                exclude=[
                    "bff",
                    "bff-rs",  # Includes multi-GB local Cargo outputs after testing.
                    "tests",
                    "data",
                    "**/__pycache__",
                    "**/*.pyc",
                    ".pytest_cache",
                    ".venv",
                ],
            )
            container_uri = self.agent_image.image_uri

        self.execution_role = iam.Role(
            self,
            "AgentCoreExecutionRole",
            role_name=f"{config.prefix}-agentcore-exec-role",
            assumed_by=iam.ServicePrincipal(
                "bedrock-agentcore.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ),
            description="Execution role for Amazon Bedrock AgentCore Runtime",
        )

        self.execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="BedrockModelInvocation",
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream",
                    "bedrock:GetInferenceProfile",
                ],
                resources=[
                    f"arn:{self.partition}:bedrock:*::foundation-model/*",
                    f"arn:{self.partition}:bedrock:*:{self.account}:inference-profile/*",
                ],
            )
        )

        self.execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="BedrockMarketplaceModelAccess",
                actions=[
                    "aws-marketplace:ViewSubscriptions",
                    "aws-marketplace:Subscribe",
                ],
                resources=["*"],
            )
        )

        self.execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="EcrAndObservability",
                actions=[
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchGetImage",
                    "ecr:GetDownloadUrlForLayer",
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:DescribeLogGroups",
                    "logs:DescribeLogStreams",
                    "logs:PutLogEvents",
                    "logs:PutResourcePolicy",
                    "xray:PutTraceSegments",
                    "xray:PutTelemetryRecords",
                    "cloudwatch:PutMetricData",
                ],
                resources=["*"],
            )
        )

        sessions_table.grant_read_write_data(self.execution_role)
        papers_bucket.grant_read_write(self.execution_role)

        # Least-privilege permissions for strands-dynamodb-storage (DynamoDBStorage + SearchVectors)
        self.execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="AgentStorageTableAccess",
                actions=[
                    "dynamodb:PutItem",
                    "dynamodb:GetItem",
                    "dynamodb:DeleteItem",
                    "dynamodb:Query",
                    "dynamodb:UpdateItem",
                ],
                resources=[agent_storage_table_arn],
            )
        )
        self.execution_role.add_to_policy(
            iam.PolicyStatement(
                sid="AgentStorageVectorSearch",
                actions=["dynamodb:SearchVectors"],
                resources=[
                    agent_storage_table_arn,
                    f"{agent_storage_table_arn}/index/*",
                ],
            )
        )
        if config.enable_code_interpreter:
            self.execution_role.add_to_policy(
                iam.PolicyStatement(
                    sid="BedrockAgentCoreCodeInterpreter",
                    actions=[
                        "bedrock-agentcore:StartCodeInterpreterSession",
                        "bedrock-agentcore:InvokeCodeInterpreter",
                        "bedrock-agentcore:GetCodeInterpreterSession",
                        "bedrock-agentcore:StopCodeInterpreterSession",
                    ],
                    resources=[
                        f"arn:{self.partition}:bedrock-agentcore:{self.region}:aws:code-interpreter/{config.code_interpreter_id}",
                        f"arn:{self.partition}:bedrock-agentcore:{self.region}:{self.account}:code-interpreter-custom/*",
                    ],
                )
            )

        # Reference the existing AWS Secrets Manager secret holding GEMINI_API_KEY
        self.gemini_api_key_secret = secretsmanager.Secret.from_secret_name_v2(
            self,
            "GeminiApiKeySecret",
            config.gemini_secret_name,
        )
        self.gemini_api_key_secret.grant_read(self.execution_role)

        if config.nemotron_secret_name:
            self.nemotron_api_key_secret = secretsmanager.Secret.from_secret_name_v2(
                self,
                "NemotronApiKeySecret",
                config.nemotron_secret_name,
            )
            self.nemotron_api_key_secret.grant_read(self.execution_role)

        if config.search_engine_secret_name:
            self.search_engine_api_key_secret = secretsmanager.Secret.from_secret_name_v2(
                self,
                "SearchEngineApiKeySecret",
                config.search_engine_secret_name,
            )
            self.search_engine_api_key_secret.grant_read(self.execution_role)

        if config.elsevier_secret_name:
            self.elsevier_api_key_secret = secretsmanager.Secret.from_secret_name_v2(
                self,
                "ElsevierApiKeySecret",
                config.elsevier_secret_name,
            )
            self.elsevier_api_key_secret.grant_read(self.execution_role)

        if config.nemotron_sagemaker_endpoint:
            self.execution_role.add_to_policy(
                iam.PolicyStatement(
                    sid="NemotronSageMakerInvoke",
                    actions=["sagemaker:InvokeEndpoint"],
                    resources=[
                        f"arn:{self.partition}:sagemaker:{self.region}:{self.account}:endpoint/{config.nemotron_sagemaker_endpoint}"
                    ],
                )
            )

        self.log_group = logs.LogGroup(
            self,
            "AgentCoreLogGroup",
            log_group_name=f"/aws/bedrock-agentcore/{config.prefix}",
            retention=logs.RetentionDays.THREE_MONTHS
            if config.is_prod
            else logs.RetentionDays.ONE_MONTH,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
        )

        if config.agentcore_network_mode == "VPC":
            private_subnet_ids = [subnet.subnet_id for subnet in vpc.private_subnets]
            network_config = bedrockagentcore.CfnRuntime.NetworkConfigurationProperty(
                network_mode="VPC",
                network_mode_config=bedrockagentcore.CfnRuntime.VpcConfigProperty(
                    security_groups=[agentcore_sg.security_group_id],
                    subnets=private_subnet_ids,
                ),
            )
        else:
            network_config = bedrockagentcore.CfnRuntime.NetworkConfigurationProperty(
                network_mode="PUBLIC",
            )

        # AgentCore Runtime accepts EITHER IAM SigV4 OR CustomJWT (never both):
        # - Behind Edge BFF (enable_alb=True): omit authorizer_configuration so BFF invokes via IAM SigV4.
        # - Headless mode (enable_alb=False): attach Cognito CustomJWTAuthorizer for direct JWT calls.
        authorizer_config = (
            None
            if config.enable_alb
            else bedrockagentcore.CfnRuntime.AuthorizerConfigurationProperty(
                custom_jwt_authorizer=bedrockagentcore.CfnRuntime.CustomJWTAuthorizerConfigurationProperty(
                    discovery_url=oidc_discovery_url,
                    allowed_clients=allowed_client_ids,
                )
            )
        )

        resolved_search_engine_url = config.search_engine_url

        # AWS::BedrockAgentCore::Runtime enforces a hard maximum of 50 EnvironmentVariables.
        # Only pass dynamic AWS resource references, CDK-configurable overrides, and values
        # that differ from backend/agent/app/config.py Settings defaults; static feature flags,
        # loop budgets, and specialist agent defaults live in Settings.
        runtime_env: dict[str, str] = {
            "AWS_REGION": self.region,
            "MODEL_PROVIDER": config.model_provider,
            "OPENROUTER_MODEL_ID": config.openrouter_model_id,
            "GEMINI_MODEL_ID": config.gemini_model_id,
            "GEMINI_THINKING_LEVEL": config.gemini_thinking_level,
            "ENABLE_NOTEBOOK": "true",
            "ENABLE_PYTHON_REPL": "true" if config.enable_code_interpreter else "false",
            "SANDBOX_BACKEND": "agentcore" if config.enable_code_interpreter else "none",
            "SANDBOX_AGENTCORE_CODE_INTERPRETER_ID": config.code_interpreter_id,
            "GEMINI_API_KEY_SECRET_ARN": config.gemini_secret_name,
            "BEDROCK_MODEL_ID": config.bedrock_model_id,
            "PAPER_STORE_BACKEND": "aws",
            "SESSION_STORAGE_BACKEND": "dynamodb",
            "AGENT_STORAGE_TABLE_NAME": agent_storage_table_name,
            "DYNAMODB_TABLE_NAME": sessions_table.table_name,
            "PAPERS_S3_BUCKET": papers_bucket.bucket_name,
            "EMBEDDING_PROVIDER": config.embedding_provider,
            "EMBEDDING_DIMENSIONS": str(config.embedding_dimensions),
            "VECTOR_INDEX_NAME": config.vector_index_name,
            "NEMOTRON_EMBED_URL": config.nemotron_embed_url,
            "NEMOTRON_EMBED_MODEL": config.nemotron_embed_model,
            "RETRIEVAL_MODE": config.retrieval_mode,
            "BM25_CANDIDATES": str(config.bm25_candidates),
            "SEARCH_ENGINE_BACKEND": config.search_engine_backend,
            "SEARCH_ENGINE_COLLECTION": config.search_engine_collection,
            "ENVIRONMENT": config.environment,
        }
        if resolved_search_engine_url:
            runtime_env["SEARCH_ENGINE_URL"] = resolved_search_engine_url
        if config.search_engine_secret_name:
            runtime_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] = config.search_engine_secret_name
        if config.nemotron_secret_name:
            runtime_env["NEMOTRON_API_KEY_SECRET_ARN"] = config.nemotron_secret_name
        if config.nemotron_sagemaker_endpoint:
            runtime_env["NEMOTRON_SAGEMAKER_ENDPOINT"] = config.nemotron_sagemaker_endpoint
        if config.elsevier_secret_name:
            runtime_env["ELSEVIER_API_KEY_SECRET_ARN"] = config.elsevier_secret_name
        if ingestion_queue is not None:
            ingestion_queue.grant_send_messages(self.execution_role)
            runtime_env["INGESTION_QUEUE_URL"] = ingestion_queue.queue_url
            runtime_env["ASYNC_FACT_EXTRACTION"] = "true"

        self.runtime = bedrockagentcore.CfnRuntime(
            self,
            "AgentCoreRuntime",
            agent_runtime_name=f"{config.safe_underscore_prefix}_runtime",
            description=f"Bedrock AgentCore Runtime for {config.prefix}",
            role_arn=self.execution_role.role_arn,
            protocol_configuration="HTTP",
            agent_runtime_artifact=bedrockagentcore.CfnRuntime.AgentRuntimeArtifactProperty(
                container_configuration=bedrockagentcore.CfnRuntime.ContainerConfigurationProperty(
                    container_uri=container_uri,
                )
            ),
            authorizer_configuration=authorizer_config,
            network_configuration=network_config,
            lifecycle_configuration=bedrockagentcore.CfnRuntime.LifecycleConfigurationProperty(
                idle_runtime_session_timeout=config.agentcore_idle_session_timeout_sec,
                max_lifetime=config.agentcore_max_lifetime_sec,
            ),
            environment_variables=runtime_env,
        )

        CfnOutput(self, "AgentRuntimeArn", value=self.runtime.attr_agent_runtime_arn)
        CfnOutput(self, "AgentRuntimeId", value=self.runtime.attr_agent_runtime_id)
        CfnOutput(self, "GeminiApiKeySecretName", value=config.gemini_secret_name)
        CfnOutput(self, "GeminiApiKeySecretArn", value=self.gemini_api_key_secret.secret_arn)
        if config.nemotron_secret_name:
            CfnOutput(self, "NemotronApiKeySecretName", value=config.nemotron_secret_name)
        if config.search_engine_secret_name:
            CfnOutput(
                self, "SearchEngineApiKeySecretName", value=config.search_engine_secret_name
            )
        if config.elsevier_secret_name:
            CfnOutput(self, "ElsevierApiKeySecretName", value=config.elsevier_secret_name)

        self.memory: bedrockagentcore.CfnMemory | None = None
        if config.enable_agentcore_memory:
            self.memory = bedrockagentcore.CfnMemory(
                self,
                "AgentCoreMemory",
                name=f"{config.safe_underscore_prefix}_memory",
                description=f"Managed conversation memory for {config.prefix}",
                event_expiry_duration=30,
                memory_execution_role_arn=self.execution_role.role_arn,
            )
            CfnOutput(self, "AgentMemoryArn", value=self.memory.attr_memory_arn)

        self.gateway: bedrockagentcore.CfnGateway | None = None
        if config.enable_agentcore_gateway:
            self.gateway = bedrockagentcore.CfnGateway(
                self,
                "AgentCoreGateway",
                name=f"{config.prefix}-gateway",
                description=f"MCP Tool Gateway for {config.prefix}",
                role_arn=self.execution_role.role_arn,
                authorizer_type="CUSTOM_JWT",
                protocol_type="MCP",
                authorizer_configuration=bedrockagentcore.CfnGateway.AuthorizerConfigurationProperty(
                    custom_jwt_authorizer=bedrockagentcore.CfnGateway.CustomJWTAuthorizerConfigurationProperty(
                        discovery_url=oidc_discovery_url,
                        allowed_clients=allowed_client_ids,
                    )
                ),
            )
            CfnOutput(self, "AgentGatewayArn", value=self.gateway.attr_gateway_arn)

        self.batch_ingestion_worker: lambda_.Function | None = None
        if ingestion_queue is not None:
            worker_env: dict[str, str] = {
                "DYNAMODB_TABLE_NAME": sessions_table.table_name,
                "AGENT_STORAGE_TABLE_NAME": agent_storage_table_name,
                "AGENT_RUNTIME_ARN": self.runtime.attr_agent_runtime_arn,
                "INGESTION_QUEUE_URL": ingestion_queue.queue_url,
            }
            if reference_crawl_queue is not None:
                worker_env["REFERENCE_CRAWL_QUEUE_URL"] = reference_crawl_queue.queue_url

            self.batch_ingestion_worker = lambda_.Function(
                self,
                "BatchIngestionWorker",
                function_name=f"{config.prefix}-batch-ingestion-worker",
                description=(
                    f"SQS-triggered batch paper ingestion dispatcher for {config.prefix} "
                    f"(ingestion concurrency {config.async_ingestion_max_concurrency}, "
                    f"crawl concurrency {config.crawl_worker_max_concurrency})"
                ),
                runtime=lambda_.Runtime.PYTHON_3_12,
                handler="ingestion_worker.handler",
                code=lambda_.Code.from_asset(str(WORKER_CODE_DIR)),
                memory_size=256,
                timeout=Duration.minutes(5),
                environment=worker_env,
                log_retention=logs.RetentionDays.ONE_MONTH,
            )
            sessions_table.grant_read_write_data(self.batch_ingestion_worker)
            ingestion_queue.grant_send_messages(self.batch_ingestion_worker)
            if reference_crawl_queue is not None:
                reference_crawl_queue.grant_send_messages(self.batch_ingestion_worker)
            self.batch_ingestion_worker.add_to_role_policy(
                iam.PolicyStatement(
                    sid="WorkerCatalogDedupRead",
                    actions=["dynamodb:GetItem", "dynamodb:Query"],
                    resources=[agent_storage_table_arn],
                )
            )
            self.batch_ingestion_worker.add_to_role_policy(
                iam.PolicyStatement(
                    sid="InvokeAgentCoreRuntime",
                    actions=[
                        "bedrock-agentcore:InvokeAgentRuntime",
                        "bedrock-agentcore:StopRuntimeSession",
                    ],
                    resources=[
                        self.runtime.attr_agent_runtime_arn,
                        f"{self.runtime.attr_agent_runtime_arn}/*",
                    ],
                )
            )
            self.batch_ingestion_worker.add_event_source(
                lambda_event_sources.SqsEventSource(
                    ingestion_queue,
                    batch_size=1,
                    max_concurrency=config.async_ingestion_max_concurrency,
                    report_batch_item_failures=True,
                )
            )
            if reference_crawl_queue is not None:
                self.batch_ingestion_worker.add_event_source(
                    lambda_event_sources.SqsEventSource(
                        reference_crawl_queue,
                        batch_size=1,
                        max_concurrency=config.crawl_worker_max_concurrency,
                        report_batch_item_failures=True,
                    )
                )
            CfnOutput(
                self,
                "BatchIngestionWorkerArn",
                value=self.batch_ingestion_worker.function_arn,
            )

        self.qdrant_keepalive: lambda_.Function | None = None
        if config.search_engine_backend == "qdrant" and resolved_search_engine_url:
            keepalive_log_group = logs.LogGroup(
                self,
                "QdrantKeepAliveLogGroup",
                log_group_name=f"/aws/lambda/{config.prefix}-qdrant-keepalive",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.DESTROY,
            )
            keepalive_env: dict[str, str] = {
                "SEARCH_ENGINE_URL": resolved_search_engine_url,
                "SEARCH_ENGINE_COLLECTION": config.search_engine_collection,
            }
            if config.search_engine_secret_name:
                keepalive_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] = config.search_engine_secret_name

            self.qdrant_keepalive = lambda_.Function(
                self,
                "QdrantKeepAlive",
                function_name=f"{config.prefix}-qdrant-keepalive",
                description=(
                    f"Scheduled keep-alive ping for Qdrant Cloud Free Tier ({config.prefix})"
                ),
                runtime=lambda_.Runtime.PYTHON_3_12,
                handler="qdrant_keepalive.handler",
                code=lambda_.Code.from_asset(str(WORKER_CODE_DIR)),
                memory_size=128,
                timeout=Duration.seconds(15),
                environment=keepalive_env,
                log_group=keepalive_log_group,
            )
            if config.search_engine_secret_name and hasattr(self, "search_engine_api_key_secret"):
                self.search_engine_api_key_secret.grant_read(self.qdrant_keepalive)

            events.Rule(
                self,
                "QdrantKeepAliveSchedule",
                rule_name=f"{config.prefix}-qdrant-keepalive",
                description="Ping Qdrant Cloud every 3 days so Free Tier cluster never suspends after 7 days idle",
                schedule=events.Schedule.rate(Duration.days(3)),
                targets=[events_targets.LambdaFunction(self.qdrant_keepalive)],
            )
            CfnOutput(
                self,
                "QdrantKeepAliveArn",
                value=self.qdrant_keepalive.function_arn,
            )

        self.fact_challenge_sweeper: lambda_.Function | None = None
        if ingestion_queue is not None:
            sweeper_log_group = logs.LogGroup(
                self,
                "FactChallengeSweeperLogGroup",
                log_group_name=f"/aws/lambda/{config.prefix}-fact-challenge-sweeper",
                retention=logs.RetentionDays.ONE_WEEK,
                removal_policy=RemovalPolicy.DESTROY,
            )
            self.fact_challenge_sweeper = lambda_.Function(
                self,
                "FactChallengeSweeper",
                function_name=f"{config.prefix}-fact-challenge-sweeper",
                description=(
                    f"Weekly zero-LLM OpenAlex delta and retraction sweeper for FACT_WATCH due items ({config.prefix})"
                ),
                runtime=lambda_.Runtime.PYTHON_3_12,
                handler="fact_challenge_sweeper.handler",
                code=lambda_.Code.from_asset(str(WORKER_CODE_DIR)),
                memory_size=128,
                timeout=Duration.seconds(60),
                environment={
                    "SESSIONS_TABLE_NAME": sessions_table.table_name,
                    "INGESTION_QUEUE_URL": ingestion_queue.queue_url,
                },
                log_group=sweeper_log_group,
            )
            sessions_table.grant_read_write_data(self.fact_challenge_sweeper)
            ingestion_queue.grant_send_messages(self.fact_challenge_sweeper)

            events.Rule(
                self,
                "FactChallengeSweeperSchedule",
                rule_name=f"{config.prefix}-fact-challenge-sweeper",
                description="Sweep due FACT_WATCH items every 7 days and enqueue SQS challenge_facts only on new literature deltas or retractions",
                schedule=events.Schedule.rate(Duration.days(7)),
                targets=[events_targets.LambdaFunction(self.fact_challenge_sweeper)],
            )
            CfnOutput(
                self,
                "FactChallengeSweeperArn",
                value=self.fact_challenge_sweeper.function_arn,
            )

