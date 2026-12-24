from __future__ import annotations

from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_cloudfront as cloudfront
from aws_cdk import aws_cloudfront_origins as origins
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_elasticloadbalancingv2 as elbv2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_secretsmanager as secretsmanager
from aws_cdk import aws_sqs as sqs
from aws_cdk import aws_wafv2 as wafv2
from config import PlatformConfig
from constructs import Construct

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DOCKER_CONTEXT = REPO_ROOT / "backend"
BFF_DOCKER_EXCLUDES = [
    "agent",
    "bff-rs",  # The ECS Python image never uses the separate Rust context.
    "tests",
    "data",
    "**/__pycache__",
    "**/*.pyc",
    ".pytest_cache",
    ".venv",
]


# SPA Content-Security-Policy (sent report-only for now). Scripts only from our origin;
# inline styles are needed for React style props and KaTeX; Google Fonts serves CSS/fonts;
# amazonaws.com / amazoncognito.com cover Cognito sign-in and presigned S3 uploads;
# images may come from paper sites over HTTPS.
SPA_CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
        "img-src 'self' data: blob: https:",
        "font-src 'self' data: https://fonts.gstatic.com",
        "connect-src 'self' https://*.amazonaws.com https://*.amazoncognito.com",
        "form-action 'self' https://*.amazoncognito.com",
        "frame-ancestors 'self'",
        "base-uri 'self'",
        "object-src 'none'",
    ]
)


def _parse_ecr_image_uri(image_uri: str) -> tuple[str, str]:
    """Extract (repository_name, tag_or_digest) from an ECR URI."""
    after_host = image_uri.split("/", 1)[1] if "/" in image_uri else image_uri
    if "@" in after_host:
        repo_name, digest = after_host.split("@", 1)
        return repo_name, digest
    if ":" in after_host:
        repo_name, tag = after_host.rsplit(":", 1)
        return repo_name, tag
    return after_host, "latest"


class EdgeStack(Stack):
    """Toggleable edge layer: serverless Lambda BFF (default) or ALB/WAF/ECS BFF, plus CloudFront + S3 SPA."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: PlatformConfig,
        vpc: ec2.IVpc,
        alb_sg: ec2.ISecurityGroup,
        sessions_table: dynamodb.ITable,
        agent_storage_table_name: str,
        agent_storage_table_arn: str,
        papers_bucket: s3.IBucket,
        agent_runtime_arn: str,
        bff_sg: ec2.ISecurityGroup | None = None,
        cognito_user_pool_id: str = "",
        cognito_user_pool_arn: str = "",
        cognito_client_id: str = "",
        ingestion_queue: sqs.IQueue | None = None,
        ingestion_dlq: sqs.IQueue | None = None,
        reference_crawl_queue: sqs.IQueue | None = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.alb: elbv2.ApplicationLoadBalancer | None = None
        self.web_acl: wafv2.CfnWebACL | None = None
        self.bff_function: lambda_.DockerImageFunction | None = None
        self.bff_function_url: lambda_.FunctionUrl | None = None
        self.site_bucket: s3.Bucket | None = None
        self.distribution: cloudfront.Distribution | None = None
        self.spa_rewrite_function: cloudfront.Function | None = None
        self.preserve_host_function: cloudfront.Function | None = None
        # Shared CloudFront -> BFF header value. Generated and stored in Secrets Manager so it
        # never appears in the template, env vars or cdk.json (CloudFront gets a dynamic reference).
        self.origin_verify_secret: secretsmanager.Secret | None = None
        if config.enable_frontend and config.use_lambda_bff and not config.origin_verify_secret:
            self.origin_verify_secret = secretsmanager.Secret(
                self,
                "OriginVerifySecret",
                description=f"X-Origin-Verify header shared by CloudFront and the {config.prefix} BFF",
                generate_secret_string=secretsmanager.SecretStringGenerator(
                    exclude_punctuation=True,
                    password_length=48,
                ),
            )

        if config.enable_frontend:
            # Keep construct ID "FrontendBucket" unchanged to preserve the stateful S3 bucket.
            self.site_bucket = s3.Bucket(
                self,
                "FrontendBucket",
                block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                encryption=s3.BucketEncryption.S3_MANAGED,
                enforce_ssl=True,
                versioned=config.is_prod,
                removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
                auto_delete_objects=not config.is_prod,
            )

        if config.use_lambda_bff:
            self._build_lambda_bff_layer(
                config=config,
                sessions_table=sessions_table,
                agent_storage_table_name=agent_storage_table_name,
                agent_storage_table_arn=agent_storage_table_arn,
                papers_bucket=papers_bucket,
                agent_runtime_arn=agent_runtime_arn,
                cognito_user_pool_id=cognito_user_pool_id,
                cognito_user_pool_arn=cognito_user_pool_arn,
                cognito_client_id=cognito_client_id,
                ingestion_queue=ingestion_queue,
                ingestion_dlq=ingestion_dlq,
                reference_crawl_queue=reference_crawl_queue,
            )
        elif config.use_ecs_bff:
            self._build_alb_layer(
                config=config,
                vpc=vpc,
                alb_sg=alb_sg,
                bff_sg=bff_sg,
                sessions_table=sessions_table,
                agent_storage_table_name=agent_storage_table_name,
                agent_storage_table_arn=agent_storage_table_arn,
                papers_bucket=papers_bucket,
                agent_runtime_arn=agent_runtime_arn,
                cognito_user_pool_id=cognito_user_pool_id,
                cognito_user_pool_arn=cognito_user_pool_arn,
                cognito_client_id=cognito_client_id,
                ingestion_queue=ingestion_queue,
                ingestion_dlq=ingestion_dlq,
                reference_crawl_queue=reference_crawl_queue,
            )

        if config.enable_frontend:
            self._build_frontend_layer(config=config)

    def _grant_bff_permissions(
        self,
        *,
        grantee: iam.IGrantable,
        config: PlatformConfig,
        sessions_table: dynamodb.ITable,
        agent_storage_table_arn: str,
        papers_bucket: s3.IBucket,
        agent_runtime_arn: str,
        cognito_user_pool_arn: str,
        ingestion_queue: sqs.IQueue | None,
        ingestion_dlq: sqs.IQueue | None,
        reference_crawl_queue: sqs.IQueue | None,
        bff_log_group_name: str,
    ) -> None:
        sessions_table.grant_read_write_data(grantee)
        papers_bucket.grant_read_write(grantee)
        if self.site_bucket is not None:
            self.site_bucket.grant_read(grantee, "index.html")
        sqs_attr_resources: list[str] = []
        if ingestion_queue is not None:
            ingestion_queue.grant_send_messages(grantee)
            sqs_attr_resources.append(ingestion_queue.queue_arn)
        if reference_crawl_queue is not None:
            reference_crawl_queue.grant_send_messages(grantee)
            sqs_attr_resources.append(reference_crawl_queue.queue_arn)
        if ingestion_dlq is not None:
            sqs_attr_resources.append(ingestion_dlq.queue_arn)
        if sqs_attr_resources:
            grantee.grant_principal.add_to_principal_policy(
                iam.PolicyStatement(
                    sid="BffSqsQueueAttributesRead",
                    actions=["sqs:GetQueueAttributes"],
                    resources=sqs_attr_resources,
                )
            )
        if cognito_user_pool_arn:
            grantee.grant_principal.add_to_principal_policy(
                iam.PolicyStatement(
                    sid="BffCognitoAdminManagement",
                    actions=[
                        "cognito-idp:ListUsers",
                        "cognito-idp:AdminGetUser",
                        "cognito-idp:AdminListGroupsForUser",
                        "cognito-idp:AdminAddUserToGroup",
                        "cognito-idp:AdminRemoveUserFromGroup",
                        "cognito-idp:ListUsersInGroup",
                    ],
                    resources=[cognito_user_pool_arn],
                )
            )
        grantee.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                sid="BffAgentStorageTableAccess",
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
        grantee.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                sid="BffAgentStorageVectorSearch",
                actions=["dynamodb:SearchVectors"],
                resources=[
                    agent_storage_table_arn,
                    f"{agent_storage_table_arn}/index/*",
                ],
            )
        )
        if config.nemotron_secret_name:
            nemotron_secret = secretsmanager.Secret.from_secret_name_v2(
                self,
                "BffNemotronApiKeySecret",
                config.nemotron_secret_name,
            )
            nemotron_secret.grant_read(grantee)
        if config.search_engine_secret_name:
            search_engine_secret = secretsmanager.Secret.from_secret_name_v2(
                self,
                "BffSearchEngineApiKeySecret",
                config.search_engine_secret_name,
            )
            search_engine_secret.grant_read(grantee)
        if config.nemotron_sagemaker_endpoint:
            grantee.grant_principal.add_to_principal_policy(
                iam.PolicyStatement(
                    sid="BffNemotronSageMakerInvoke",
                    actions=["sagemaker:InvokeEndpoint"],
                    resources=[
                        f"arn:{self.partition}:sagemaker:{self.region}:{self.account}:endpoint/{config.nemotron_sagemaker_endpoint}"
                    ],
                )
            )
        grantee.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                sid="InvokeAgentCoreRuntime",
                actions=["bedrock-agentcore:InvokeAgentRuntime"],
                resources=[agent_runtime_arn, f"{agent_runtime_arn}/*"],
            )
        )
        batch_worker_log_group_name = f"/aws/lambda/{config.prefix}-batch-ingestion-worker"
        grantee.grant_principal.add_to_principal_policy(
            iam.PolicyStatement(
                sid="ReadObservabilityCloudWatchLogs",
                actions=[
                    "logs:DescribeLogGroups",
                    "logs:FilterLogEvents",
                ],
                resources=[
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:*",
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:{bff_log_group_name}:*",
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:/aws/bedrock-agentcore/*:*",
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:{batch_worker_log_group_name}:*",
                ],
            )
        )

    def _build_bff_env(
        self,
        *,
        config: PlatformConfig,
        sessions_table: dynamodb.ITable,
        agent_storage_table_name: str,
        papers_bucket: s3.IBucket,
        agent_runtime_arn: str,
        cognito_user_pool_id: str,
        cognito_client_id: str,
        ingestion_queue: sqs.IQueue | None,
        ingestion_dlq: sqs.IQueue | None,
        reference_crawl_queue: sqs.IQueue | None = None,
        bff_log_group_name: str,
        include_aws_region: bool,
    ) -> dict[str, str]:
        batch_worker_log_group_name = f"/aws/lambda/{config.prefix}-batch-ingestion-worker"
        bff_env: dict[str, str] = {
            "AGENT_RUNTIME_ARN": agent_runtime_arn,
            "AGENT_STORAGE_TABLE_NAME": agent_storage_table_name,
            "DYNAMODB_TABLE_NAME": sessions_table.table_name,
            "PAPERS_S3_BUCKET": papers_bucket.bucket_name,
            "BFF_LOG_GROUP_NAME": bff_log_group_name,
            "BATCH_WORKER_LOG_GROUP_NAME": batch_worker_log_group_name,
            "AGENTCORE_LOG_GROUP_PREFIX": "/aws/bedrock-agentcore/runtimes/",
            "BFF_COMPUTE_MODE": config.bff_compute_mode,
            "REQUIRE_AUTH_HEADER": "true",
            "COGNITO_USER_POOL_ID": cognito_user_pool_id,
            "COGNITO_CLIENT_ID": cognito_client_id,
            "ENVIRONMENT": config.environment,
            "MODEL_PROVIDER": config.model_provider,
            "OPENROUTER_MODEL_ID": config.openrouter_model_id,
            "GEMINI_MODEL_ID": config.gemini_model_id,
            "GEMINI_THINKING_LEVEL": config.gemini_thinking_level,
            "GEMINI_API_KEY_SECRET_NAME": config.gemini_secret_name,
            "BEDROCK_MODEL_ID": config.bedrock_model_id,
            "AGENTCORE_NETWORK_MODE": config.agentcore_network_mode,
            "PAPER_STORE_BACKEND": "aws",
            "SESSION_STORAGE_BACKEND": "dynamodb",
            "EMBEDDING_PROVIDER": config.embedding_provider,
            "EMBEDDING_DIMENSIONS": str(config.embedding_dimensions),
            "VECTOR_INDEX_NAME": config.vector_index_name,
            "NEMOTRON_EMBED_URL": config.nemotron_embed_url,
            "NEMOTRON_EMBED_MODEL": config.nemotron_embed_model,
            "RETRIEVAL_MODE": config.retrieval_mode,
            "BM25_CANDIDATES": str(config.bm25_candidates),
            "SEARCH_ENGINE_BACKEND": config.search_engine_backend,
            "SEARCH_ENGINE_COLLECTION": config.search_engine_collection,
            "ENABLE_WAF": str(config.enable_waf and config.use_ecs_bff).lower(),
            "ENABLE_FRONTEND": str(config.enable_frontend).lower(),
            "UNAUTH_RATE_LIMIT_PER_MIN": str(config.waf_unauthenticated_rate_limit),
            "WAF_AUTHENTICATED_RATE_LIMIT": str(config.waf_authenticated_rate_limit),
            "TRUSTED_PROXY_HOPS": (
                "1"
                if config.use_lambda_bff
                else ("2" if config.enable_frontend else "1")
            ),
            "ENABLE_AGENTCORE_MEMORY": str(config.enable_agentcore_memory).lower(),
            "AUTO_CRAWL_REFERENCES": str(config.auto_crawl_references).lower(),
            "CRAWL_MAX_DEPTH": str(config.crawl_max_depth),
            "CRAWL_MAX_PAPERS": str(config.crawl_max_papers),
            "CRAWL_MAX_REFS_PER_PAPER": str(config.crawl_max_refs_per_paper),
            "CRAWL_MAX_ACTIVE_JOBS": str(config.crawl_max_active_jobs),
            "CRAWL_WORKER_MAX_CONCURRENCY": str(config.crawl_worker_max_concurrency),
        }
        if include_aws_region:
            bff_env["AWS_REGION"] = self.region
        if config.search_engine_url:
            bff_env["SEARCH_ENGINE_URL"] = config.search_engine_url
        if config.search_engine_secret_name:
            bff_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] = config.search_engine_secret_name
        if self.origin_verify_secret is not None:
            bff_env["ORIGIN_VERIFY_SECRET_ARN"] = self.origin_verify_secret.secret_arn
            bff_env["ORIGIN_VERIFY_MODE"] = config.origin_verify_mode
        elif config.origin_verify_secret:
            # Preserve enforcement for existing manually configured origins, including ECS.
            bff_env["ORIGIN_VERIFY_SECRET"] = config.origin_verify_secret
        if ingestion_queue is not None:
            bff_env["INGESTION_QUEUE_URL"] = ingestion_queue.queue_url
            bff_env["ASYNC_INGESTION_MAX_CONCURRENCY"] = str(config.async_ingestion_max_concurrency)
            bff_env["ASYNC_FACT_EXTRACTION"] = "true"
        if ingestion_dlq is not None:
            bff_env["INGESTION_DLQ_URL"] = ingestion_dlq.queue_url
        if reference_crawl_queue is not None:
            bff_env["REFERENCE_CRAWL_QUEUE_URL"] = reference_crawl_queue.queue_url
        bff_env["ADMIN_GROUP_NAME"] = "admin"
        if config.admin_emails:
            bff_env["ADMIN_EMAILS"] = config.admin_emails
        if config.nemotron_secret_name:
            bff_env["NEMOTRON_API_KEY_SECRET_ARN"] = config.nemotron_secret_name
        if config.nemotron_sagemaker_endpoint:
            bff_env["NEMOTRON_SAGEMAKER_ENDPOINT"] = config.nemotron_sagemaker_endpoint
        if self.site_bucket is not None:
            bff_env["FRONTEND_S3_BUCKET"] = self.site_bucket.bucket_name
        return bff_env

    def _build_lambda_bff_layer(
        self,
        *,
        config: PlatformConfig,
        sessions_table: dynamodb.ITable,
        agent_storage_table_name: str,
        agent_storage_table_arn: str,
        papers_bucket: s3.IBucket,
        agent_runtime_arn: str,
        cognito_user_pool_id: str = "",
        cognito_user_pool_arn: str = "",
        cognito_client_id: str = "",
        ingestion_queue: sqs.IQueue | None = None,
        ingestion_dlq: sqs.IQueue | None = None,
        reference_crawl_queue: sqs.IQueue | None = None,
    ) -> None:
        bff_log_group_name = f"/aws/lambda/{config.prefix}-bff"
        log_group = logs.LogGroup(
            self,
            "BffLambdaLogGroup",
            log_group_name=bff_log_group_name,
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
        )

        if config.bff_image_uri:
            repo_name, tag_or_digest = _parse_ecr_image_uri(config.bff_image_uri)
            repo = ecr.Repository.from_repository_name(self, "BffEcrRepository", repo_name)
            docker_code = lambda_.DockerImageCode.from_ecr(
                repo,
                tag_or_digest=tag_or_digest,
            )
        else:
            docker_code = lambda_.DockerImageCode.from_image_asset(
                str(BACKEND_DOCKER_CONTEXT / "bff-rs"),
                file="Dockerfile",
                platform=ecr_assets.Platform.LINUX_ARM64,
                exclude=["target", ".git", "*.log"],
            )

        bff_env = self._build_bff_env(
            config=config,
            sessions_table=sessions_table,
            agent_storage_table_name=agent_storage_table_name,
            papers_bucket=papers_bucket,
            agent_runtime_arn=agent_runtime_arn,
            cognito_user_pool_id=cognito_user_pool_id,
            cognito_client_id=cognito_client_id,
            ingestion_queue=ingestion_queue,
            ingestion_dlq=ingestion_dlq,
            reference_crawl_queue=reference_crawl_queue,
            bff_log_group_name=bff_log_group_name,
            include_aws_region=False,  # AWS_REGION is reserved and injected automatically by Lambda
        )
        bff_env.update(
            {
                "AWS_LWA_PORT": "8080",
                "AWS_LWA_INVOKE_MODE": "response_stream",
                "AWS_LWA_READINESS_CHECK_PATH": "/ping",
                "AWS_LWA_READINESS_CHECK_PORT": "8080",
                "AWS_LWA_ASYNC_INIT": "true",
            }
        )

        self.bff_function = lambda_.DockerImageFunction(
            self,
            "BffFunction",
            function_name=f"{config.prefix}-bff",
            description=(
                f"Serverless Edge BFF (Rust/Axum + Lambda Web Adapter SSE streaming) for {config.prefix}"
            ),
            code=docker_code,
            architecture=lambda_.Architecture.ARM_64,
            memory_size=config.bff_lambda_memory_mib,
            timeout=Duration.minutes(15),
            environment=bff_env,
            log_group=log_group,
        )
        self._grant_bff_permissions(
            grantee=self.bff_function,
            config=config,
            sessions_table=sessions_table,
            agent_storage_table_arn=agent_storage_table_arn,
            papers_bucket=papers_bucket,
            agent_runtime_arn=agent_runtime_arn,
            cognito_user_pool_arn=cognito_user_pool_arn,
            ingestion_queue=ingestion_queue,
            ingestion_dlq=ingestion_dlq,
            reference_crawl_queue=reference_crawl_queue,
            bff_log_group_name=bff_log_group_name,
        )

        if self.origin_verify_secret is not None:
            self.origin_verify_secret.grant_read(self.bff_function)

        self.bff_function_url = self.bff_function.add_function_url(
            auth_type=lambda_.FunctionUrlAuthType.NONE,
            invoke_mode=lambda_.InvokeMode.RESPONSE_STREAM,
        )
        CfnOutput(self, "BffFunctionUrl", value=self.bff_function_url.url)
        CfnOutput(self, "BffFunctionArn", value=self.bff_function.function_arn)

    def _build_alb_layer(
        self,
        *,
        config: PlatformConfig,
        vpc: ec2.IVpc,
        alb_sg: ec2.ISecurityGroup,
        sessions_table: dynamodb.ITable,
        agent_storage_table_name: str,
        agent_storage_table_arn: str,
        papers_bucket: s3.IBucket,
        agent_runtime_arn: str,
        bff_sg: ec2.ISecurityGroup | None = None,
        cognito_user_pool_id: str = "",
        cognito_user_pool_arn: str = "",
        cognito_client_id: str = "",
        ingestion_queue: sqs.IQueue | None = None,
        ingestion_dlq: sqs.IQueue | None = None,
        reference_crawl_queue: sqs.IQueue | None = None,
    ) -> None:
        self.alb = elbv2.ApplicationLoadBalancer(
            self,
            "EdgeAlb",
            load_balancer_name=f"{config.prefix}-alb"[:32],
            vpc=vpc,
            internet_facing=True,
            security_group=alb_sg,
            drop_invalid_header_fields=True,
            idle_timeout=Duration.seconds(300),
        )

        cluster = ecs.Cluster(
            self,
            "EdgeCluster",
            cluster_name=f"{config.prefix}-edge-cluster",
            vpc=vpc,
            container_insights_v2=(
                (
                    ecs.ContainerInsights.ENHANCED
                    if config.is_prod
                    else ecs.ContainerInsights.ENABLED
                )
                if config.enable_container_insights
                else ecs.ContainerInsights.DISABLED
            ),
        )

        task_def = ecs.FargateTaskDefinition(
            self,
            "BffTaskDef",
            cpu=config.bff_cpu,
            memory_limit_mib=config.bff_memory_mib,
            runtime_platform=ecs.RuntimePlatform(
                cpu_architecture=ecs.CpuArchitecture.ARM64,
                operating_system_family=ecs.OperatingSystemFamily.LINUX,
            ),
        )

        ecs_log_group_name = f"/aws/ecs/{config.prefix}-bff"
        log_group = logs.LogGroup(
            self,
            "BffLogGroup",
            log_group_name=ecs_log_group_name,
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
        )

        self._grant_bff_permissions(
            grantee=task_def.task_role,
            config=config,
            sessions_table=sessions_table,
            agent_storage_table_arn=agent_storage_table_arn,
            papers_bucket=papers_bucket,
            agent_runtime_arn=agent_runtime_arn,
            cognito_user_pool_arn=cognito_user_pool_arn,
            ingestion_queue=ingestion_queue,
            ingestion_dlq=ingestion_dlq,
            reference_crawl_queue=reference_crawl_queue,
            bff_log_group_name=ecs_log_group_name,
        )

        if config.bff_image_uri:
            container_image = ecs.ContainerImage.from_registry(config.bff_image_uri)
        else:
            container_image = ecs.ContainerImage.from_asset(
                str(BACKEND_DOCKER_CONTEXT),
                file="bff/Dockerfile",
                platform=ecr_assets.Platform.LINUX_ARM64,
                exclude=BFF_DOCKER_EXCLUDES,
            )

        bff_env = self._build_bff_env(
            config=config,
            sessions_table=sessions_table,
            agent_storage_table_name=agent_storage_table_name,
            papers_bucket=papers_bucket,
            agent_runtime_arn=agent_runtime_arn,
            cognito_user_pool_id=cognito_user_pool_id,
            cognito_client_id=cognito_client_id,
            ingestion_queue=ingestion_queue,
            ingestion_dlq=ingestion_dlq,
            reference_crawl_queue=reference_crawl_queue,
            bff_log_group_name=ecs_log_group_name,
            include_aws_region=True,
        )

        container = task_def.add_container(
            "BffContainer",
            image=container_image,
            logging=ecs.LogDrivers.aws_logs(stream_prefix="bff", log_group=log_group),
            environment=bff_env,
        )
        container.add_port_mappings(ecs.PortMapping(container_port=8080))

        service = ecs.FargateService(
            self,
            "BffService",
            cluster=cluster,
            task_definition=task_def,
            desired_count=config.bff_min_capacity,
            vpc_subnets=ec2.SubnetSelection(subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS),
            security_groups=[bff_sg] if bff_sg is not None else None,
        )

        scaling = service.auto_scale_task_count(
            min_capacity=config.bff_min_capacity,
            max_capacity=10 if config.is_prod else 4,
        )
        scaling.scale_on_cpu_utilization(
            "CpuScaling",
            target_utilization_percent=70,
            scale_in_cooldown=Duration.seconds(60),
            scale_out_cooldown=Duration.seconds(30),
        )

        listener = self.alb.add_listener("HttpListener", port=80, open=False)
        health_check = elbv2.HealthCheck(
            path="/ping",
            healthy_http_codes="200",
            interval=Duration.seconds(30),
            timeout=Duration.seconds(5),
        )
        if config.enable_frontend:
            # CloudFront only forwards /api/* to the ALB; reject direct scanner probes
            # (/, /boaform/*, /metrics, etc.) at the ALB before they reach ECS.
            target_group = elbv2.ApplicationTargetGroup(
                self,
                "BffTargetGroup",
                vpc=vpc,
                port=8080,
                protocol=elbv2.ApplicationProtocol.HTTP,
                targets=[service],
                health_check=health_check,
            )
            listener.add_action(
                "DefaultDenyDirectAlb",
                action=elbv2.ListenerAction.fixed_response(
                    status_code=403,
                    content_type="text/plain",
                    message_body="Forbidden",
                ),
            )
            conditions: list[elbv2.ListenerCondition] = [
                elbv2.ListenerCondition.path_patterns(["/api/*"]),
            ]
            if config.origin_verify_secret:
                conditions.append(
                    elbv2.ListenerCondition.http_header(
                        "X-Origin-Verify", [config.origin_verify_secret]
                    )
                )
            listener.add_action(
                "AllowCloudFrontApiOnly",
                priority=10,
                conditions=conditions,
                action=elbv2.ListenerAction.forward([target_group]),
            )
        else:
            listener.add_targets(
                "BffTargetGroup",
                port=8080,
                protocol=elbv2.ApplicationProtocol.HTTP,
                targets=[service],
                health_check=health_check,
            )

        CfnOutput(self, "AlbDnsName", value=self.alb.load_balancer_dns_name)

        if config.enable_waf:
            # Behind CloudFront, aggregate by client IP from X-Forwarded-For so users sharing
            # an edge PoP do not share one bucket; fall back to direct source IP without CloudFront.
            rate_limit_key_kwargs: dict = (
                {
                    "aggregate_key_type": "FORWARDED_IP",
                    "forwarded_ip_config": wafv2.CfnWebACL.ForwardedIPConfigurationProperty(
                        header_name="X-Forwarded-For",
                        fallback_behavior="MATCH",
                    ),
                }
                if config.enable_frontend
                else {"aggregate_key_type": "IP"}
            )
            rate_limit_block_action = wafv2.CfnWebACL.RuleActionProperty(
                block=wafv2.CfnWebACL.BlockActionProperty(
                    custom_response=wafv2.CfnWebACL.CustomResponseProperty(
                        response_code=429,
                    )
                )
            )
            self.web_acl = wafv2.CfnWebACL(
                self,
                "EdgeWebAcl",
                name=f"{config.prefix}-waf",
                scope="REGIONAL",
                default_action=wafv2.CfnWebACL.DefaultActionProperty(allow={}),
                visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                    cloud_watch_metrics_enabled=True,
                    metric_name=f"{config.safe_underscore_prefix}_waf",
                    sampled_requests_enabled=True,
                ),
                rules=[
                    wafv2.CfnWebACL.RuleProperty(
                        name="AWSManagedRulesCommonRuleSet",
                        priority=1,
                        override_action=wafv2.CfnWebACL.OverrideActionProperty(none={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            managed_rule_group_statement=wafv2.CfnWebACL.ManagedRuleGroupStatementProperty(
                                vendor_name="AWS",
                                name="AWSManagedRulesCommonRuleSet",
                                rule_action_overrides=[
                                    wafv2.CfnWebACL.RuleActionOverrideProperty(
                                        name="SizeRestrictions_BODY",
                                        action_to_use=wafv2.CfnWebACL.RuleActionProperty(
                                            count={}
                                        ),
                                    )
                                ],
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="CommonRuleSet",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="AWSManagedRulesKnownBadInputsRuleSet",
                        priority=2,
                        override_action=wafv2.CfnWebACL.OverrideActionProperty(none={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            managed_rule_group_statement=wafv2.CfnWebACL.ManagedRuleGroupStatementProperty(
                                vendor_name="AWS",
                                name="AWSManagedRulesKnownBadInputsRuleSet",
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="KnownBadInputs",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="AWSManagedRulesAmazonIpReputationList",
                        priority=3,
                        override_action=wafv2.CfnWebACL.OverrideActionProperty(none={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            managed_rule_group_statement=wafv2.CfnWebACL.ManagedRuleGroupStatementProperty(
                                vendor_name="AWS",
                                name="AWSManagedRulesAmazonIpReputationList",
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="AmazonIpReputationList",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="BlockScannerPaths",
                        priority=4,
                        action=wafv2.CfnWebACL.RuleActionProperty(block={}),
                        statement=wafv2.CfnWebACL.StatementProperty(
                            regex_match_statement=wafv2.CfnWebACL.RegexMatchStatementProperty(
                                regex_string=r"(/\.(env|git|hg|svn)|/wp-(admin|login|includes|content)|/phpmyadmin|/boaform|/actuator|\.php($|\?))",
                                field_to_match=wafv2.CfnWebACL.FieldToMatchProperty(uri_path={}),
                                text_transformations=[
                                    wafv2.CfnWebACL.TextTransformationProperty(
                                        priority=0,
                                        type="URL_DECODE",
                                    ),
                                    wafv2.CfnWebACL.TextTransformationProperty(
                                        priority=1,
                                        type="LOWERCASE",
                                    ),
                                ],
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="BlockScannerPaths",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="RateLimitUnauthenticatedPerIp",
                        priority=5,
                        action=rate_limit_block_action,
                        statement=wafv2.CfnWebACL.StatementProperty(
                            rate_based_statement=wafv2.CfnWebACL.RateBasedStatementProperty(
                                limit=config.waf_unauthenticated_rate_limit,
                                evaluation_window_sec=config.waf_unauthenticated_rate_window_sec,
                                scope_down_statement=wafv2.CfnWebACL.StatementProperty(
                                    not_statement=wafv2.CfnWebACL.NotStatementProperty(
                                        statement=wafv2.CfnWebACL.StatementProperty(
                                            byte_match_statement=(
                                                wafv2.CfnWebACL.ByteMatchStatementProperty(
                                                    field_to_match=(
                                                        wafv2.CfnWebACL.FieldToMatchProperty(
                                                            single_header={"Name": "authorization"}
                                                        )
                                                    ),
                                                    positional_constraint="STARTS_WITH",
                                                    search_string="bearer ",
                                                    text_transformations=[
                                                        wafv2.CfnWebACL.TextTransformationProperty(
                                                            priority=0,
                                                            type="LOWERCASE",
                                                        )
                                                    ],
                                                )
                                            )
                                        )
                                    )
                                ),
                                **rate_limit_key_kwargs,
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="RateLimitUnauthenticatedPerIp",
                            sampled_requests_enabled=True,
                        ),
                    ),
                    wafv2.CfnWebACL.RuleProperty(
                        name="RateLimitPerIp",
                        priority=6,
                        action=rate_limit_block_action,
                        statement=wafv2.CfnWebACL.StatementProperty(
                            rate_based_statement=wafv2.CfnWebACL.RateBasedStatementProperty(
                                limit=config.waf_authenticated_rate_limit,
                                evaluation_window_sec=config.waf_authenticated_rate_window_sec,
                                **rate_limit_key_kwargs,
                            )
                        ),
                        visibility_config=wafv2.CfnWebACL.VisibilityConfigProperty(
                            cloud_watch_metrics_enabled=True,
                            metric_name="RateLimitPerIp",
                            sampled_requests_enabled=True,
                        ),
                    ),
                ],
            )
            wafv2.CfnWebACLAssociation(
                self,
                "AlbWafAssociation",
                resource_arn=self.alb.load_balancer_arn,
                web_acl_arn=self.web_acl.attr_arn,
            )

    def _build_frontend_layer(self, *, config: PlatformConfig) -> None:
        assert self.site_bucket is not None

        if self.bff_function_url is not None or self.alb is not None:
            self.preserve_host_function = cloudfront.Function(
                self,
                "PreservePublicHostFunction",
                function_name=f"{config.prefix}-preserve-host"[:64],
                comment=(
                    f"Forward public Host header as X-Forwarded-Host for {config.prefix} share previews"
                ),
                runtime=cloudfront.FunctionRuntime.JS_2_0,
                code=cloudfront.FunctionCode.from_inline(
                    "function handler(event) {\n"
                    "  var request = event.request;\n"
                    "  if (request.headers && request.headers.host && request.headers.host.value) {\n"
                    "    request.headers['x-forwarded-host'] = { value: request.headers.host.value };\n"
                    "  }\n"
                    "  return request;\n"
                    "}\n"
                ),
            )

        # Same headers as the managed SECURITY_HEADERS policy, plus a report-only CSP: browsers
        # log violations to the console without blocking anything. Switch it to an enforced
        # content_security_policy once the console shows no violations in normal use.
        spa_headers_policy = cloudfront.ResponseHeadersPolicy(
            self,
            "SpaSecurityHeadersPolicy",
            response_headers_policy_name=f"{config.prefix}-spa-security-headers"[:128],
            security_headers_behavior=cloudfront.ResponseSecurityHeadersBehavior(
                strict_transport_security=cloudfront.ResponseHeadersStrictTransportSecurity(
                    access_control_max_age=Duration.days(365), override=False
                ),
                content_type_options=cloudfront.ResponseHeadersContentTypeOptions(override=False),
                frame_options=cloudfront.ResponseHeadersFrameOptions(
                    frame_option=cloudfront.HeadersFrameOption.SAMEORIGIN, override=False
                ),
                referrer_policy=cloudfront.ResponseHeadersReferrerPolicy(
                    referrer_policy=cloudfront.HeadersReferrerPolicy.STRICT_ORIGIN_WHEN_CROSS_ORIGIN,
                    override=False,
                ),
                xss_protection=cloudfront.ResponseHeadersXSSProtection(
                    protection=True, mode_block=True, override=False
                ),
            ),
            custom_headers_behavior=cloudfront.ResponseCustomHeadersBehavior(
                custom_headers=[
                    cloudfront.ResponseCustomHeader(
                        header="Content-Security-Policy-Report-Only",
                        value=SPA_CONTENT_SECURITY_POLICY,
                        override=False,
                    )
                ]
            ),
        )

        additional_behaviors: dict[str, cloudfront.BehaviorOptions] = {}
        if self.bff_function_url is not None:
            # Shared fact pages and pictures are the same for everyone. The app loads both when a link
            # is shared, so messaging apps get their preview from the edge. The BFF sets how long.
            share_cache_policy = cloudfront.CachePolicy(
                self,
                "SharedFactCachePolicy",
                cache_policy_name=f"{config.prefix}-shared-facts",
                comment="Shared fact pages and preview pictures",
                min_ttl=Duration.seconds(0),
                default_ttl=Duration.seconds(0),
                max_ttl=Duration.hours(1),
            )
            fn_origin_kwargs: dict = {
                "read_timeout": Duration.seconds(60),
            }
            if self.origin_verify_secret is not None:
                fn_origin_kwargs["custom_headers"] = {
                    # Resolved by CloudFormation at deploy time ({{resolve:secretsmanager:...}}).
                    "X-Origin-Verify": self.origin_verify_secret.secret_value.unsafe_unwrap()
                }
            elif config.origin_verify_secret:
                fn_origin_kwargs["custom_headers"] = {"X-Origin-Verify": config.origin_verify_secret}
            bff_origin = origins.FunctionUrlOrigin(
                self.bff_function_url,
                **fn_origin_kwargs,
            )
            # Must precede /api/*: CloudFront uses the first matching pattern.
            additional_behaviors["/api/feed/*/og-image.png"] = cloudfront.BehaviorOptions(
                origin=bff_origin,
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                allowed_methods=cloudfront.AllowedMethods.ALLOW_GET_HEAD,
                cache_policy=share_cache_policy,
                origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
            )
            additional_behaviors["/api/public/papers/*/og-image.png"] = cloudfront.BehaviorOptions(
                origin=bff_origin,
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                allowed_methods=cloudfront.AllowedMethods.ALLOW_GET_HEAD,
                cache_policy=share_cache_policy,
                origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
            )
            additional_behaviors["/api/*"] = cloudfront.BehaviorOptions(
                origin=bff_origin,
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                allowed_methods=cloudfront.AllowedMethods.ALLOW_ALL,
                cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
                origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
            )
            # Shared facts and shared papers: the BFF adds the link preview to the app's page.
            for share_path in ("/facts/*", "/paper/*"):
                additional_behaviors[share_path] = cloudfront.BehaviorOptions(
                    response_headers_policy=spa_headers_policy,
                    origin=bff_origin,
                    viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                    allowed_methods=cloudfront.AllowedMethods.ALLOW_GET_HEAD_OPTIONS,
                    cache_policy=share_cache_policy,
                    origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER_EXCEPT_HOST_HEADER,
                    function_associations=[
                        cloudfront.FunctionAssociation(
                            function=self.preserve_host_function,
                            event_type=cloudfront.FunctionEventType.VIEWER_REQUEST,
                        )
                    ],
                )
        elif self.alb is not None:
            origin_kwargs: dict = {
                "protocol_policy": cloudfront.OriginProtocolPolicy.HTTP_ONLY,
                "read_timeout": Duration.seconds(60),
            }
            if config.origin_verify_secret:
                origin_kwargs["custom_headers"] = {
                    "X-Origin-Verify": config.origin_verify_secret
                }
            alb_origin = origins.LoadBalancerV2Origin(
                self.alb,
                **origin_kwargs,
            )
            additional_behaviors["/api/*"] = cloudfront.BehaviorOptions(
                origin=alb_origin,
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                allowed_methods=cloudfront.AllowedMethods.ALLOW_ALL,
                cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
                origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER,
            )
            additional_behaviors["/facts/*"] = cloudfront.BehaviorOptions(
                response_headers_policy=spa_headers_policy,
                origin=alb_origin,
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                allowed_methods=cloudfront.AllowedMethods.ALLOW_GET_HEAD_OPTIONS,
                cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
                origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER,
                function_associations=[
                    cloudfront.FunctionAssociation(
                        function=self.preserve_host_function,
                        event_type=cloudfront.FunctionEventType.VIEWER_REQUEST,
                    )
                ],
            )

        self.spa_rewrite_function = cloudfront.Function(
            self,
            "SpaRoutingFunction",
            function_name=f"{config.prefix}-spa-rewrite"[:64],
            comment=f"Rewrite extensionless SPA paths to /index.html for {config.prefix}",
            runtime=cloudfront.FunctionRuntime.JS_2_0,
            code=cloudfront.FunctionCode.from_inline(
                "function handler(event) {\n"
                "  var request = event.request;\n"
                "  var uri = request.uri || '/';\n"
                "  if (uri === '/' || uri.endsWith('/')) {\n"
                "    request.uri = '/index.html';\n"
                "    return request;\n"
                "  }\n"
                "  var lastSegment = uri.substring(uri.lastIndexOf('/') + 1);\n"
                "  if (!lastSegment.includes('.')) {\n"
                "    request.uri = '/index.html';\n"
                "  }\n"
                "  return request;\n"
                "}\n"
            ),
        )

        self.distribution = cloudfront.Distribution(
            self,
            "FrontendDistribution",
            comment=f"{config.prefix} SPA and API edge distribution",
            default_root_object="index.html",
            default_behavior=cloudfront.BehaviorOptions(
                origin=origins.S3BucketOrigin.with_origin_access_control(self.site_bucket),
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                response_headers_policy=spa_headers_policy,
                cache_policy=cloudfront.CachePolicy.CACHING_OPTIMIZED,
                function_associations=[
                    cloudfront.FunctionAssociation(
                        function=self.spa_rewrite_function,
                        event_type=cloudfront.FunctionEventType.VIEWER_REQUEST,
                    )
                ],
            ),
            additional_behaviors=additional_behaviors,
        )

        CfnOutput(self, "FrontendBucketName", value=self.site_bucket.bucket_name)
        CfnOutput(self, "FrontendDistributionId", value=self.distribution.distribution_id)
        CfnOutput(
            self, "CloudFrontUrl", value=f"https://{self.distribution.distribution_domain_name}"
        )
