from __future__ import annotations

from pathlib import Path

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_cloudfront as cloudfront
from aws_cdk import aws_cloudfront_origins as origins
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecr_assets as ecr_assets
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_elasticloadbalancingv2 as elbv2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_secretsmanager as secretsmanager
from aws_cdk import aws_sqs as sqs
from aws_cdk import aws_wafv2 as wafv2
from config import PlatformConfig
from constructs import Construct

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DOCKER_CONTEXT = REPO_ROOT / "backend"


class EdgeStack(Stack):
    """Toggleable edge layer: ALB + ECS Fargate BFF, AWS WAFv2, and CloudFront + S3 frontend."""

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
        opensearch_endpoint: str = "",
        opensearch_arn: str = "",
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.alb: elbv2.ApplicationLoadBalancer | None = None
        self.web_acl: wafv2.CfnWebACL | None = None
        self.site_bucket: s3.Bucket | None = None
        self.distribution: cloudfront.Distribution | None = None
        self.spa_rewrite_function: cloudfront.Function | None = None

        if config.enable_alb:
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
                opensearch_endpoint=opensearch_endpoint,
                opensearch_arn=opensearch_arn,
            )

        if config.enable_frontend:
            self._build_frontend_layer(config=config)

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
        opensearch_endpoint: str = "",
        opensearch_arn: str = "",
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

        sessions_table.grant_read_write_data(task_def.task_role)
        papers_bucket.grant_read_write(task_def.task_role)
        sqs_attr_resources: list[str] = []
        if ingestion_queue is not None:
            ingestion_queue.grant_send_messages(task_def.task_role)
            sqs_attr_resources.append(ingestion_queue.queue_arn)
        if ingestion_dlq is not None:
            sqs_attr_resources.append(ingestion_dlq.queue_arn)
        if sqs_attr_resources:
            task_def.task_role.add_to_policy(
                iam.PolicyStatement(
                    sid="BffSqsQueueAttributesRead",
                    actions=["sqs:GetQueueAttributes"],
                    resources=sqs_attr_resources,
                )
            )
        if cognito_user_pool_arn:
            task_def.task_role.add_to_policy(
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
        task_def.task_role.add_to_policy(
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
        task_def.task_role.add_to_policy(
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
            nemotron_secret.grant_read(task_def.task_role)
        if config.search_engine_secret_name:
            search_engine_secret = secretsmanager.Secret.from_secret_name_v2(
                self,
                "BffSearchEngineApiKeySecret",
                config.search_engine_secret_name,
            )
            search_engine_secret.grant_read(task_def.task_role)
        if config.nemotron_sagemaker_endpoint:
            task_def.task_role.add_to_policy(
                iam.PolicyStatement(
                    sid="BffNemotronSageMakerInvoke",
                    actions=["sagemaker:InvokeEndpoint"],
                    resources=[
                        f"arn:{self.partition}:sagemaker:{self.region}:{self.account}:endpoint/{config.nemotron_sagemaker_endpoint}"
                    ],
                )
            )
        task_def.task_role.add_to_policy(
            iam.PolicyStatement(
                sid="InvokeAgentCoreRuntime",
                actions=["bedrock-agentcore:InvokeAgentRuntime"],
                resources=[agent_runtime_arn, f"{agent_runtime_arn}/*"],
            )
        )
        batch_worker_log_group_name = f"/aws/lambda/{config.prefix}-batch-ingestion-worker"
        task_def.task_role.add_to_policy(
            iam.PolicyStatement(
                sid="ReadObservabilityCloudWatchLogs",
                actions=[
                    "logs:DescribeLogGroups",
                    "logs:FilterLogEvents",
                ],
                resources=[
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:*",
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:/aws/ecs/{config.prefix}-bff:*",
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:/aws/bedrock-agentcore/*:*",
                    f"arn:{self.partition}:logs:{self.region}:{self.account}:log-group:{batch_worker_log_group_name}:*",
                ],
            )
        )

        if config.bff_image_uri:
            container_image = ecs.ContainerImage.from_registry(config.bff_image_uri)
        else:
            container_image = ecs.ContainerImage.from_asset(
                str(BACKEND_DOCKER_CONTEXT),
                file="bff/Dockerfile",
                platform=ecr_assets.Platform.LINUX_ARM64,
                exclude=[
                    "agent",
                    "tests",
                    "data",
                    "**/__pycache__",
                    "**/*.pyc",
                    ".pytest_cache",
                    ".venv",
                ],
            )

        log_group = logs.LogGroup(
            self,
            "BffLogGroup",
            log_group_name=f"/aws/ecs/{config.prefix}-bff",
            retention=logs.RetentionDays.ONE_MONTH,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
        )

        resolved_search_engine_url = config.search_engine_url or opensearch_endpoint
        bff_env: dict[str, str] = {
            "AWS_REGION": self.region,
            "AGENT_RUNTIME_ARN": agent_runtime_arn,
            "AGENT_STORAGE_TABLE_NAME": agent_storage_table_name,
            "DYNAMODB_TABLE_NAME": sessions_table.table_name,
            "PAPERS_S3_BUCKET": papers_bucket.bucket_name,
            "BFF_LOG_GROUP_NAME": log_group.log_group_name,
            "BATCH_WORKER_LOG_GROUP_NAME": batch_worker_log_group_name,
            "AGENTCORE_LOG_GROUP_PREFIX": "/aws/bedrock-agentcore/runtimes/",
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
            "RERANKER_PROVIDER": config.reranker_provider,
            "RERANKER_URL": config.reranker_url,
            "RERANKER_MODEL_ID": config.reranker_model_id,
            "RERANKER_CANDIDATES": str(config.reranker_candidates),
            "RERANKER_BUDGET_MS": str(config.reranker_budget_ms),
            "RERANKER_SKIP_MARGIN": str(config.reranker_skip_margin),
            "RETRIEVAL_MODE": config.retrieval_mode,
            "BM25_CANDIDATES": str(config.bm25_candidates),
            "SEARCH_ENGINE_BACKEND": config.search_engine_backend,
            "SEARCH_ENGINE_COLLECTION": config.search_engine_collection,
            "ENABLE_WAF": str(config.enable_waf).lower(),
            "ENABLE_FRONTEND": str(config.enable_frontend).lower(),
            "UNAUTH_RATE_LIMIT_PER_MIN": str(config.waf_unauthenticated_rate_limit),
            "WAF_AUTHENTICATED_RATE_LIMIT": str(config.waf_authenticated_rate_limit),
            "TRUSTED_PROXY_HOPS": "2" if config.enable_frontend else "1",
            "ENABLE_AGENTCORE_MEMORY": str(config.enable_agentcore_memory).lower(),
            "AUTO_CRAWL_REFERENCES": str(config.auto_crawl_references).lower(),
            "CRAWL_MAX_DEPTH": str(config.crawl_max_depth),
            "CRAWL_MAX_PAPERS": str(config.crawl_max_papers),
            "CRAWL_MAX_REFS_PER_PAPER": str(config.crawl_max_refs_per_paper),
            "CRAWL_MAX_ACTIVE_JOBS": str(config.crawl_max_active_jobs),
        }
        if config.reranker_aws_region:
            bff_env["RERANKER_AWS_REGION"] = config.reranker_aws_region
        if config.reranker_fallback_embed_model:
            bff_env["RERANKER_FALLBACK_EMBED_MODEL"] = config.reranker_fallback_embed_model
        if resolved_search_engine_url:
            bff_env["SEARCH_ENGINE_URL"] = resolved_search_engine_url
        if config.search_engine_secret_name:
            bff_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] = config.search_engine_secret_name
        if config.origin_verify_secret:
            bff_env["ORIGIN_VERIFY_SECRET"] = config.origin_verify_secret
        if ingestion_queue is not None:
            bff_env["INGESTION_QUEUE_URL"] = ingestion_queue.queue_url
            bff_env["ASYNC_INGESTION_MAX_CONCURRENCY"] = str(config.async_ingestion_max_concurrency)
            bff_env["ASYNC_FACT_EXTRACTION"] = "true"
        if ingestion_dlq is not None:
            bff_env["INGESTION_DLQ_URL"] = ingestion_dlq.queue_url
        bff_env["ADMIN_GROUP_NAME"] = "admin"
        if config.admin_emails:
            bff_env["ADMIN_EMAILS"] = config.admin_emails
        if config.nemotron_secret_name:
            bff_env["NEMOTRON_API_KEY_SECRET_ARN"] = config.nemotron_secret_name
        if config.nemotron_sagemaker_endpoint:
            bff_env["NEMOTRON_SAGEMAKER_ENDPOINT"] = config.nemotron_sagemaker_endpoint
        if opensearch_arn:
            task_def.task_role.add_to_policy(
                iam.PolicyStatement(
                    sid="BffOpenSearchDomainAccess",
                    actions=[
                        "es:ESHttpGet",
                        "es:ESHttpPost",
                        "es:ESHttpPut",
                        "es:ESHttpDelete",
                        "es:ESHttpHead",
                    ],
                    resources=[f"{opensearch_arn}/*"],
                )
            )
        if config.reranker_provider == "bedrock":
            task_def.task_role.add_to_policy(
                iam.PolicyStatement(
                    sid="BffBedrockRerankAccess",
                    actions=["bedrock:Rerank", "bedrock:InvokeModel"],
                    resources=[
                        f"arn:{self.partition}:bedrock:*::foundation-model/cohere.rerank-*",
                        f"arn:{self.partition}:bedrock:*::foundation-model/amazon.rerank-*",
                    ],
                )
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

        additional_behaviors: dict[str, cloudfront.BehaviorOptions] = {}
        if self.alb is not None:
            origin_kwargs: dict = {
                "protocol_policy": cloudfront.OriginProtocolPolicy.HTTP_ONLY,
                "read_timeout": Duration.seconds(60),
            }
            if config.origin_verify_secret:
                origin_kwargs["custom_headers"] = {
                    "X-Origin-Verify": config.origin_verify_secret
                }
            additional_behaviors["/api/*"] = cloudfront.BehaviorOptions(
                origin=origins.LoadBalancerV2Origin(
                    self.alb,
                    **origin_kwargs,
                ),
                viewer_protocol_policy=cloudfront.ViewerProtocolPolicy.REDIRECT_TO_HTTPS,
                allowed_methods=cloudfront.AllowedMethods.ALLOW_ALL,
                cache_policy=cloudfront.CachePolicy.CACHING_DISABLED,
                origin_request_policy=cloudfront.OriginRequestPolicy.ALL_VIEWER,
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
                response_headers_policy=cloudfront.ResponseHeadersPolicy.SECURITY_HEADERS,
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
