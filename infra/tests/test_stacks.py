"""AWS CDK stack synthesis assertion tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template

INFRA_DIR = Path(__file__).resolve().parents[1]
if str(INFRA_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_DIR))

from platform_app import build_app  # noqa: E402

TEST_ENV = cdk.Environment(account="123456789012", region="eu-north-1")
TEST_AGENT_IMAGE = "123456789012.dkr.ecr.eu-north-1.amazonaws.com/paper-qa-agent:v1"
TEST_BFF_IMAGE = "123456789012.dkr.ecr.eu-north-1.amazonaws.com/paper-qa-bff:v1"


@pytest.fixture(scope="module")
def prod_templates() -> dict[str, Template]:
    """Synthesize the real prod cdk.json configuration once and share templates across assertions."""
    cdk_json = json.loads((INFRA_DIR / "cdk.json").read_text(encoding="utf-8"))
    app = build_app(
        context={
            **cdk_json["context"],
            "project_name": "paper-qa",
            "environment": "prod",
            "enable_frontend": True,
            "enable_alb": True,
            "enable_async_ingestion": True,
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
        },
        env=TEST_ENV,
    )
    return {stack.stack_name: Template.from_stack(stack) for stack in app.node.children}


def test_prod_stacks_synthesis_and_storage_wiring(prod_templates: dict[str, Template]) -> None:
    assert set(prod_templates.keys()) == {
        "paper-qa-prod-network",
        "paper-qa-prod-auth",
        "paper-qa-prod-data",
        "paper-qa-prod-agentcore",
        "paper-qa-prod-edge",
    }

    data_tpl = prod_templates["paper-qa-prod-data"]
    data_tpl.resource_count_is("AWS::DynamoDB::Table", 3)
    data_tpl.resource_count_is("AWS::SQS::Queue", 3)
    data_tpl.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "TableName": "paper-qa-prod-agent-storage",
            "BillingMode": "PAY_PER_REQUEST",
            "KeySchema": [
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            "TimeToLiveSpecification": {"AttributeName": "expireAt", "Enabled": True},
            "VectorIndexes": [
                {
                    "IndexName": "vector_index",
                    "VectorAttribute": {"AttributeName": "vector"},
                    "SearchSchema": [{"AttributeName": "pk", "SearchSchemaElementType": "HASH"}],
                    "Projection": {"ProjectionType": "ALL"},
                    "Dimensions": 2048,
                    "DistanceFunction": "COSINE",
                }
            ],
        },
    )
    data_tpl.has_resource_properties(
        "AWS::DynamoDB::Table",
        {"TableName": "paper-qa-prod-sessions", "StreamSpecification": Match.absent()},
    )
    data_tpl.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "PublicAccessBlockConfiguration": {
                "BlockPublicAcls": True,
                "BlockPublicPolicy": True,
                "IgnorePublicAcls": True,
                "RestrictPublicBuckets": True,
            }
        },
    )

    ac_tpl = prod_templates["paper-qa-prod-agentcore"]
    ac_tpl.resource_count_is("AWS::BedrockAgentCore::Memory", 0)
    ac_tpl.has_resource_properties(
        "AWS::BedrockAgentCore::Runtime",
        {
            "ProtocolConfiguration": "HTTP",
            "NetworkConfiguration": {"NetworkMode": "PUBLIC"},
            "LifecycleConfiguration": {
                "IdleRuntimeSessionTimeout": 180,
                "MaxLifetime": 3600,
            },
            "AuthorizerConfiguration": Match.absent(),
            "EnvironmentVariables": Match.object_like(
                {
                    "PAPER_STORE_BACKEND": "aws",
                    "SESSION_STORAGE_BACKEND": "dynamodb",
                    "AGENT_STORAGE_TABLE_NAME": "paper-qa-prod-agent-storage",
                    "EMBEDDING_PROVIDER": "nemotron",
                    "EMBEDDING_DIMENSIONS": "2048",
                    "VECTOR_INDEX_NAME": "vector_index",
                    "NEMOTRON_EMBED_URL": "https://openrouter.ai/api/v1/embeddings",
                    "NEMOTRON_EMBED_MODEL": "nvidia/nemotron-3.5-embed-1b",
                    "RETRIEVAL_MODE": "hybrid",
                    "SEARCH_ENGINE_BACKEND": "qdrant",
                    "SEARCH_ENGINE_COLLECTION": "paper_chunks",
                    "SEARCH_ENGINE_URL": Match.any_value(),
                    "SEARCH_ENGINE_API_KEY_SECRET_ARN": "prod_qdrant_api_key_research_papers",
                    "ELSEVIER_API_KEY_SECRET_ARN": "prod_elsevier_api_key_research_papers",
                    "INGESTION_QUEUE_URL": Match.any_value(),
                    "ASYNC_FACT_EXTRACTION": "true",
                    "SANDBOX_BACKEND": "agentcore",
                    "SANDBOX_AGENTCORE_CODE_INTERPRETER_ID": "aws.codeinterpreter.v1",
                }
            ),
        },
    )
    ac_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like({"Sid": "AgentStorageVectorSearch", "Action": "dynamodb:SearchVectors"}),
                        Match.object_like({"Action": Match.array_with(["sqs:SendMessage"])}),
                    ]
                )
            }
        },
    )
    ac_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Action": Match.array_with(["sqs:SendMessage"]),
                            }
                        ),
                    ]
                )
            }
        },
    )
    ac_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "BedrockAgentCoreCodeInterpreter",
                                "Action": Match.array_with(
                                    [
                                        "bedrock-agentcore:StartCodeInterpreterSession",
                                        "bedrock-agentcore:InvokeCodeInterpreter",
                                        "bedrock-agentcore:StopCodeInterpreterSession",
                                    ]
                                ),
                            }
                        )
                    ]
                )
            }
        },
    )
    ac_tpl.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "paper-qa-prod-batch-ingestion-worker",
            "Runtime": "python3.12",
            "Handler": "ingestion_worker.handler",
            "Timeout": 300,
            "Environment": {
                "Variables": Match.object_like(
                    {
                        "DYNAMODB_TABLE_NAME": Match.any_value(),
                        "AGENT_STORAGE_TABLE_NAME": "paper-qa-prod-agent-storage",
                        "REFERENCE_CRAWL_QUEUE_URL": Match.any_value(),
                    }
                )
            },
        },
    )
    ac_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "WorkerCatalogDedupRead",
                                "Action": ["dynamodb:GetItem", "dynamodb:Query"],
                            }
                        ),
                        Match.object_like(
                            {
                                "Sid": "InvokeAgentCoreRuntime",
                                "Action": [
                                    "bedrock-agentcore:InvokeAgentRuntime",
                                    "bedrock-agentcore:StopRuntimeSession",
                                ],
                            }
                        ),
                    ]
                )
            }
        },
    )
    ac_tpl.resource_count_is("AWS::Lambda::EventSourceMapping", 2)
    ac_tpl.has_resource_properties(
        "AWS::Lambda::EventSourceMapping",
        {
            "BatchSize": 1,
            "FunctionResponseTypes": ["ReportBatchItemFailures"],
            "ScalingConfig": {"MaximumConcurrency": 10},
        },
    )
    ac_tpl.has_resource_properties(
        "AWS::Lambda::EventSourceMapping",
        {
            "BatchSize": 1,
            "FunctionResponseTypes": ["ReportBatchItemFailures"],
            "ScalingConfig": {"MaximumConcurrency": 10},
        },
    )
    data_tpl.has_resource_properties(
        "AWS::SQS::Queue",
        {
            "QueueName": "paper-qa-prod-ingestion-queue",
            "RedrivePolicy": Match.object_like({"maxReceiveCount": 3}),
        },
    )
    data_tpl.has_resource_properties(
        "AWS::SQS::Queue",
        {
            "QueueName": "paper-qa-prod-reference-crawl-queue",
            "MessageRetentionPeriod": 1209600,
            "RedrivePolicy": Match.object_like({"maxReceiveCount": 3}),
        },
    )

    edge_tpl = prod_templates["paper-qa-prod-edge"]
    edge_tpl.resource_count_is("AWS::ElasticLoadBalancingV2::LoadBalancer", 0)
    edge_tpl.resource_count_is("AWS::ECS::Service", 0)
    edge_tpl.resource_count_is("AWS::WAFv2::WebACL", 0)
    edge_tpl.resource_count_is("AWS::CloudFront::Distribution", 1)
    edge_tpl.resource_count_is("AWS::Lambda::Url", 1)
    edge_tpl.has_resource_properties(
        "AWS::CloudFront::ResponseHeadersPolicy",
        {
            "ResponseHeadersPolicyConfig": Match.object_like(
                {
                    "CustomHeadersConfig": {
                        "Items": [
                            Match.object_like(
                                {"Header": "Content-Security-Policy-Report-Only"}
                            )
                        ]
                    }
                }
            )
        },
    )

    # Origin-verify secret lives in Secrets Manager; CloudFront gets a dynamic reference and the
    # Lambda gets only the ARN, never the value. Default rollout mode is "report".
    edge_tpl.resource_count_is("AWS::SecretsManager::Secret", 1)
    functions = edge_tpl.find_resources(
        "AWS::Lambda::Function", {"Properties": {"FunctionName": "paper-qa-prod-bff"}}
    )
    bff_env = next(iter(functions.values()))["Properties"]["Environment"]["Variables"]
    assert "ORIGIN_VERIFY_SECRET" not in bff_env
    assert "ORIGIN_VERIFY_SECRET_ARN" in bff_env
    assert bff_env["ORIGIN_VERIFY_MODE"] == "report"
    dist = next(iter(edge_tpl.find_resources("AWS::CloudFront::Distribution").values()))
    origin_headers = [
        h
        for o in dist["Properties"]["DistributionConfig"]["Origins"]
        for h in o.get("OriginCustomHeaders", [])
        if h["HeaderName"] == "X-Origin-Verify"
    ]
    assert len(origin_headers) == 1
    assert "resolve:secretsmanager" in json.dumps(origin_headers[0]["HeaderValue"])
    edge_tpl.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "paper-qa-prod-bff",
            "PackageType": "Image",
            "Architectures": ["arm64"],
            "MemorySize": 512,
            "Timeout": 900,
        },
    )
    edge_tpl.has_resource_properties(
        "AWS::Lambda::Url",
        {
            "AuthType": "NONE",
            "InvokeMode": "RESPONSE_STREAM",
        },
    )
    edge_tpl.has_resource_properties(
        "AWS::Logs::LogGroup",
        {
            "LogGroupName": "/aws/lambda/paper-qa-prod-bff",
            "RetentionInDays": 30,
        },
    )
    bff_fns = edge_tpl.find_resources("AWS::Lambda::Function")
    bff_fn = next(
        fn for fn in bff_fns.values() if fn["Properties"].get("FunctionName") == "paper-qa-prod-bff"
    )
    bff_env = bff_fn["Properties"]["Environment"]["Variables"]
    assert "AWS_REGION" not in bff_env  # Reserved by AWS Lambda runtime
    assert bff_env["BFF_COMPUTE_MODE"] == "lambda"
    assert bff_env["AWS_LWA_INVOKE_MODE"] == "response_stream"
    assert bff_env["AWS_LWA_READINESS_CHECK_PATH"] == "/ping"
    assert bff_env["AWS_LWA_PORT"] == "8080"
    assert bff_env["AWS_LWA_ASYNC_INIT"] == "true"
    assert bff_env["BFF_LOG_GROUP_NAME"] == "/aws/lambda/paper-qa-prod-bff"
    assert "COGNITO_USER_POOL_ID" in bff_env
    assert bff_env["UNAUTH_RATE_LIMIT_PER_MIN"] == "100"
    assert bff_env["WAF_AUTHENTICATED_RATE_LIMIT"] == "2000"
    assert bff_env["TRUSTED_PROXY_HOPS"] == "1"
    assert not any(k.startswith("RERANKER_") for k in bff_env)
    assert bff_env["SEARCH_ENGINE_BACKEND"] == "qdrant"
    assert "SEARCH_ENGINE_URL" in bff_env
    assert bff_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] == "prod_qdrant_api_key_research_papers"
    assert bff_env["BATCH_WORKER_LOG_GROUP_NAME"] == "/aws/lambda/paper-qa-prod-batch-ingestion-worker"
    assert bff_env["AUTO_CRAWL_REFERENCES"] == "false"
    assert bff_env["CRAWL_MAX_DEPTH"] == "1"
    assert bff_env["CRAWL_MAX_PAPERS"] == "200"
    assert bff_env["CRAWL_MAX_REFS_PER_PAPER"] == "200"
    assert bff_env["CRAWL_MAX_ACTIVE_JOBS"] == "0"
    assert bff_env["CRAWL_WORKER_MAX_CONCURRENCY"] == "10"
    assert bff_env["ASYNC_FACT_EXTRACTION"] == "true"
    assert bff_env["ASYNC_INGESTION_MAX_CONCURRENCY"] == "10"
    assert "INGESTION_QUEUE_URL" in bff_env
    assert "REFERENCE_CRAWL_QUEUE_URL" in bff_env
    edge_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "ReadObservabilityCloudWatchLogs",
                                "Resource": Match.array_with(
                                    [
                                        {
                                            "Fn::Join": [
                                                "",
                                                [
                                                    "arn:",
                                                    {"Ref": "AWS::Partition"},
                                                    ":logs:eu-north-1:123456789012:log-group:/aws/lambda/paper-qa-prod-bff:*",
                                                ],
                                            ]
                                        },
                                        {
                                            "Fn::Join": [
                                                "",
                                                [
                                                    "arn:",
                                                    {"Ref": "AWS::Partition"},
                                                    ":logs:eu-north-1:123456789012:log-group:/aws/lambda/paper-qa-prod-batch-ingestion-worker:*",
                                                ],
                                            ]
                                        },
                                    ]
                                ),
                            }
                        ),
                    ]
                )
            }
        },
    )


def test_vpc_security_groups_configured_least_privilege(
    prod_templates: dict[str, Template],
) -> None:
    """Verify least-privilege TCP 8080 BFF security group, zero OpenSearch, and zero NAT Gateways."""
    data_tpl = prod_templates["paper-qa-prod-data"]
    net_tpl = prod_templates["paper-qa-prod-network"]
    data_tpl.resource_count_is("AWS::OpenSearchService::Domain", 0)
    net_tpl.resource_count_is("AWS::EC2::NatGateway", 0)
    net_tpl.resource_count_is("AWS::EC2::EIP", 0)
    subnets = net_tpl.find_resources("AWS::EC2::Subnet")
    isolated_cidrs = sorted(
        s["Properties"]["CidrBlock"]
        for k, s in subnets.items()
        if "isolatedSubnet" in k
    )
    assert isolated_cidrs == ["10.0.6.0/24", "10.0.7.0/24", "10.0.8.0/24"]
    net_tpl.has_resource_properties(
        "AWS::EC2::SecurityGroup",
        {"GroupName": "paper-qa-prod-bff-sg"},
    )
    all_sgs = net_tpl.find_resources("AWS::EC2::SecurityGroup")
    assert all(
        sg["Properties"].get("GroupName") != "paper-qa-prod-opensearch-sg"
        for sg in all_sgs.values()
    )
    ingress_rules = net_tpl.find_resources("AWS::EC2::SecurityGroupIngress")
    bff_port_8080_rules = [
        r["Properties"]
        for r in ingress_rules.values()
        if r["Properties"].get("FromPort") == 8080
        and r["Properties"].get("ToPort") == 8080
        and "SourceSecurityGroupId" in r["Properties"]
    ]
    assert len(bff_port_8080_rules) == 1


def test_cloudfront_spa_function_leaves_api_errors_untouched(
    prod_templates: dict[str, Template],
) -> None:
    """SPA deep-link rewrite runs only on S3 default behavior; /api/* errors are untouched."""
    edge_tpl = prod_templates["paper-qa-prod-edge"]
    edge_tpl.resource_count_is("AWS::CloudFront::Function", 2)
    edge_tpl.has_resource_properties(
        "AWS::CloudFront::Function",
        {
            "Name": "paper-qa-prod-spa-rewrite",
            "FunctionConfig": Match.object_like({"Runtime": "cloudfront-js-2.0"}),
        },
    )
    dists = edge_tpl.find_resources("AWS::CloudFront::Distribution")
    dist_cfg = next(iter(dists.values()))["Properties"]["DistributionConfig"]
    assert "CustomErrorResponses" not in dist_cfg
    default_fn_assocs = dist_cfg["DefaultCacheBehavior"].get("FunctionAssociations", [])
    assert len(default_fn_assocs) == 1
    assert default_fn_assocs[0]["EventType"] == "viewer-request"
    for behavior in dist_cfg.get("CacheBehaviors", []):
        if behavior.get("PathPattern") == "/api/*":
            assert not behavior.get("FunctionAssociations")


def test_dynamodb_search_backend_omits_qdrant_keepalive() -> None:
    """Switching search_engine_backend=dynamodb omits OpenSearch and Qdrant keep-alive resources."""
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "dev",
            "search_engine_backend": "dynamodb",
            "bff_compute_mode": "ecs",
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
        },
        env=TEST_ENV,
    )
    stacks = {s.stack_name: Template.from_stack(s) for s in app.node.children}
    stacks["paper-qa-dev-data"].resource_count_is("AWS::OpenSearchService::Domain", 0)
    stacks["paper-qa-dev-agentcore"].resource_count_is("AWS::Events::Rule", 0)
    stacks["paper-qa-dev-edge"].has_resource_properties(
        "AWS::ECS::Service",
        {"DesiredCount": 1},
    )


def test_prod_fact_challenge_sweeper_lambda_log_retention_and_schedule(
    prod_templates: dict[str, Template],
) -> None:
    """Prod AgentCore stack provisions the weekly $0-LLM Fact Challenge Delta Sweeper with 7-day log retention."""
    agentcore_tpl = prod_templates["paper-qa-prod-agentcore"]
    agentcore_tpl.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "paper-qa-prod-fact-challenge-sweeper",
            "Handler": "fact_challenge_sweeper.handler",
            "MemorySize": 128,
            "Timeout": 60,
        },
    )
    agentcore_tpl.has_resource_properties(
        "AWS::Logs::LogGroup",
        {
            "LogGroupName": "/aws/lambda/paper-qa-prod-fact-challenge-sweeper",
            "RetentionInDays": 7,
        },
    )
    agentcore_tpl.has_resource_properties(
        "AWS::Events::Rule",
        {
            "Name": "paper-qa-prod-fact-challenge-sweeper",
            "ScheduleExpression": "rate(7 days)",
        },
    )


def test_cdk_json_preserves_prod_cloudfront_auth_and_cors_origins(
    prod_templates: dict[str, Template],
) -> None:
    """Ensure infra/cdk.json keeps the production CloudFront origin in Cognito & S3 CORS."""
    prod_templates["paper-qa-prod-auth"].has_resource_properties(
        "AWS::Cognito::UserPool",
        {
            "UserAttributeUpdateSettings": {
                "AttributesRequireVerificationBeforeUpdate": ["email"],
            },
        },
    )
    prod_templates["paper-qa-prod-auth"].has_resource_properties(
        "AWS::Cognito::UserPoolClient",
        {
            "CallbackURLs": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"]),
            "LogoutURLs": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"]),
            "AllowedOAuthScopes": Match.array_with(["aws.cognito.signin.user.admin"]),
            "ExplicitAuthFlows": Match.array_with(
                ["ALLOW_USER_SRP_AUTH", "ALLOW_REFRESH_TOKEN_AUTH"]
            ),
            "RefreshTokenValidity": 7 * 24 * 60,
            "TokenValidityUnits": Match.object_like({"RefreshToken": "minutes"}),
        },
    )
    prod_templates["paper-qa-prod-data"].has_resource_properties(
        "AWS::S3::Bucket",
        {
            "CorsConfiguration": {
                "CorsRules": Match.array_with(
                    [Match.object_like({"AllowedOrigins": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"])})]
                )
            }
        },
    )


def test_agentcore_runtime_env_vars_stay_within_aws_50_limit(
    prod_templates: dict[str, Template],
) -> None:
    """AWS::BedrockAgentCore::Runtime enforces a hard maximum of 50 EnvironmentVariables."""
    runtimes = prod_templates["paper-qa-prod-agentcore"].find_resources("AWS::BedrockAgentCore::Runtime")
    assert len(runtimes) == 1
    env_vars = next(iter(runtimes.values()))["Properties"]["EnvironmentVariables"]
    assert len(env_vars) <= 50, f"At most 50 EnvironmentVariables allowed, got {len(env_vars)}"


@pytest.mark.parametrize(
    ("frontend", "manual_secret", "managed"),
    [(True, "", True), (True, "explicit-test-value", False), (False, "", False)],
)
def test_lambda_origin_verification_rollout(
    frontend: bool, manual_secret: str, managed: bool
) -> None:
    """Only new CloudFront-backed origins should opt into the managed secret rollout."""
    app = build_app(
        context={
            "environment": "dev",
            "enable_frontend": frontend,
            "enable_alb": True,
            "bff_compute_mode": "lambda",
            "origin_verify_mode": "enforce" if managed else "report",
            "origin_verify_secret": manual_secret,
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
        },
        env=TEST_ENV,
    )
    edge = Template.from_stack(next(s for s in app.node.children if s.stack_name.endswith("-edge")))
    edge.resource_count_is("AWS::SecretsManager::Secret", int(managed))
    functions = edge.find_resources(
        "AWS::Lambda::Function", {"Properties": {"FunctionName": "paper-qa-dev-bff"}}
    )
    env = next(iter(functions.values()))["Properties"]["Environment"]["Variables"]
    assert ("ORIGIN_VERIFY_SECRET_ARN" in env) == managed
    assert env.get("ORIGIN_VERIFY_SECRET", "") == manual_secret
    if managed:
        assert env["ORIGIN_VERIFY_MODE"] == "enforce"
    else:
        # A manual secret must keep the BFF's default enforcement, even during rollout.
        assert "ORIGIN_VERIFY_MODE" not in env


def test_edge_hardening_and_headless_mode_toggles() -> None:
    """Verify optional CloudFront origin-verify + prefix list lockdown and headless mode toggle."""
    hardened = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "prod",
            "enable_frontend": True,
            "enable_alb": True,
            "enable_waf": True,
            "bff_compute_mode": "ecs",
            "origin_verify_secret": "cf-origin-secret-token",
            "cloudfront_prefix_list_id": "pl-3b927c52",
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
            "auth_callback_urls": ["https://papers.example.com"],
            "auth_logout_urls": ["https://papers.example.com"],
        },
        env=TEST_ENV,
    )
    h_stacks = {s.stack_name: s for s in hardened.node.children}
    Template.from_stack(h_stacks["paper-qa-prod-network"]).has_resource_properties(
        "AWS::EC2::SecurityGroupIngress",
        {"FromPort": 80, "ToPort": 80, "IpProtocol": "tcp", "SourcePrefixListId": "pl-3b927c52"},
    )
    edge_tpl = Template.from_stack(h_stacks["paper-qa-prod-edge"])
    edge_tpl.has_resource_properties(
        "AWS::ElasticLoadBalancingV2::ListenerRule",
        {
            "Priority": 10,
            "Conditions": Match.array_with(
                [
                    {"Field": "path-pattern", "PathPatternConfig": {"Values": ["/api/*"]}},
                    {"Field": "http-header", "HttpHeaderConfig": {"HttpHeaderName": "X-Origin-Verify", "Values": ["cf-origin-secret-token"]}},
                ]
            ),
        },
    )

    headless = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "dev",
            "enable_frontend": False,
            "enable_alb": False,
            "enable_waf": False,
            "agentcore_network_mode": "PUBLIC",
            "agent_image_uri": TEST_AGENT_IMAGE,
        },
        env=TEST_ENV,
    )
    d_stacks = {s.stack_name: s for s in headless.node.children}
    assert "paper-qa-dev-edge" not in d_stacks
    Template.from_stack(d_stacks["paper-qa-dev-agentcore"]).has_resource_properties(
        "AWS::BedrockAgentCore::Runtime",
        {"AuthorizerConfiguration": Match.object_like({"CustomJWTAuthorizer": Match.object_like({})})},
    )


def test_waf_rate_limit_overrides_and_direct_alb_ip_mode() -> None:
    """Direct ALB without CloudFront aggregates by source IP and honors context rate overrides."""
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "dev",
            "enable_frontend": False,
            "enable_alb": True,
            "enable_waf": True,
            "bff_compute_mode": "ecs",
            "waf_unauthenticated_rate_limit": 50,
            "waf_unauthenticated_rate_window_sec": 60,
            "waf_authenticated_rate_limit": 1500,
            "waf_authenticated_rate_window_sec": 300,
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
        },
        env=TEST_ENV,
    )
    edge_tpl = Template.from_stack(
        next(s for s in app.node.children if s.stack_name == "paper-qa-dev-edge")
    )
    edge_tpl.has_resource_properties(
        "AWS::WAFv2::WebACL",
        {
            "Rules": Match.array_with(
                [
                    Match.object_like(
                        {
                            "Name": "RateLimitUnauthenticatedPerIp",
                            "Statement": {
                                "RateBasedStatement": Match.object_like(
                                    {
                                        "Limit": 50,
                                        "EvaluationWindowSec": 60,
                                        "AggregateKeyType": "IP",
                                    }
                                )
                            },
                        }
                    ),
                    Match.object_like(
                        {
                            "Name": "RateLimitPerIp",
                            "Statement": {
                                "RateBasedStatement": Match.object_like(
                                    {
                                        "Limit": 1500,
                                        "EvaluationWindowSec": 300,
                                        "AggregateKeyType": "IP",
                                    }
                                )
                            },
                        }
                    ),
                ]
            )
        },
    )
    task_defs = edge_tpl.find_resources("AWS::ECS::TaskDefinition")
    bff_container = next(iter(task_defs.values()))["Properties"]["ContainerDefinitions"][0]
    bff_env = {entry["Name"]: entry["Value"] for entry in bff_container["Environment"]}
    assert bff_env["UNAUTH_RATE_LIMIT_PER_MIN"] == "50"
    assert bff_env["WAF_AUTHENTICATED_RATE_LIMIT"] == "1500"
    assert bff_env["TRUSTED_PROXY_HOPS"] == "1"


def test_admin_group_and_bff_admin_and_sqs_policies(prod_templates: dict[str, Template]) -> None:
    """Verify Cognito admin group and scoped BFF IAM permissions for user directory & SQS metrics."""
    auth_tpl = prod_templates["paper-qa-prod-auth"]
    auth_tpl.has_resource_properties(
        "AWS::Cognito::UserPoolGroup",
        {"GroupName": "admin"},
    )

    edge_tpl = prod_templates["paper-qa-prod-edge"]
    edge_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "BffSqsQueueAttributesRead",
                                "Action": "sqs:GetQueueAttributes",
                            }
                        ),
                        Match.object_like(
                            {
                                "Sid": "BffCognitoAdminManagement",
                                "Action": Match.array_with(
                                    [
                                        "cognito-idp:ListUsers",
                                        "cognito-idp:AdminAddUserToGroup",
                                        "cognito-idp:AdminRemoveUserFromGroup",
                                    ]
                                ),
                            }
                        ),
                    ]
                )
            }
        },
    )
    bff_fns = edge_tpl.find_resources("AWS::Lambda::Function")
    bff_fn = next(
        fn for fn in bff_fns.values() if fn["Properties"].get("FunctionName") == "paper-qa-prod-bff"
    )
    bff_env = bff_fn["Properties"]["Environment"]["Variables"]
    assert bff_env["ADMIN_GROUP_NAME"] == "admin"
    assert "INGESTION_DLQ_URL" in bff_env


def test_qdrant_backend_and_secret_wiring() -> None:
    """Qdrant backend omits OpenSearch, wires secret ARN, and stays within AgentCore 50-env limit."""
    qdrant_url = "https://example.eu-central-1-0.aws.cloud.qdrant.io"
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "prod",
            "search_engine_backend": "qdrant",
            "search_engine_url": qdrant_url,
            "search_engine_secret_name": "prod_qdrant_api_key_research_papers",
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
        },
        env=TEST_ENV,
    )
    stacks = {s.stack_name: Template.from_stack(s) for s in app.node.children}
    stacks["paper-qa-prod-data"].resource_count_is("AWS::OpenSearchService::Domain", 0)

    agent_tpl = stacks["paper-qa-prod-agentcore"]
    runtimes = agent_tpl.find_resources("AWS::BedrockAgentCore::Runtime")
    rt_env = next(iter(runtimes.values()))["Properties"]["EnvironmentVariables"]
    assert rt_env["SEARCH_ENGINE_BACKEND"] == "qdrant"
    assert rt_env["SEARCH_ENGINE_URL"] == qdrant_url
    assert rt_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] == "prod_qdrant_api_key_research_papers"
    assert len(rt_env) <= 50
    agent_tpl.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "paper-qa-prod-qdrant-keepalive",
            "Handler": "qdrant_keepalive.handler",
            "MemorySize": 128,
            "Timeout": 15,
        },
    )
    agent_tpl.has_resource_properties(
        "AWS::Logs::LogGroup",
        {
            "LogGroupName": "/aws/lambda/paper-qa-prod-qdrant-keepalive",
            "RetentionInDays": 7,
        },
    )
    agent_tpl.has_resource_properties(
        "AWS::Events::Rule",
        {
            "Name": "paper-qa-prod-qdrant-keepalive",
            "ScheduleExpression": "rate(3 days)",
        },
    )

    edge_tpl = stacks["paper-qa-prod-edge"]
    bff_fns = edge_tpl.find_resources("AWS::Lambda::Function")
    bff_fn = next(
        fn for fn in bff_fns.values() if fn["Properties"].get("FunctionName") == "paper-qa-prod-bff"
    )
    bff_env = bff_fn["Properties"]["Environment"]["Variables"]
    assert bff_env["SEARCH_ENGINE_BACKEND"] == "qdrant"
    assert bff_env["SEARCH_ENGINE_URL"] == qdrant_url
    assert bff_env["SEARCH_ENGINE_API_KEY_SECRET_ARN"] == "prod_qdrant_api_key_research_papers"

    # Verify serverless prod stacks have zero imports on paper-qa-prod-network (safe for NAT removal)
    assert "paper-qa-prod-network:" not in json.dumps(agent_tpl.to_json())
    assert "paper-qa-prod-network:" not in json.dumps(edge_tpl.to_json())

    # Verify CloudFront /api/* uses ALL_VIEWER_EXCEPT_HOST_HEADER so Lambda Function URL accepts requests
    dists = edge_tpl.find_resources("AWS::CloudFront::Distribution")
    dist_cfg = next(iter(dists.values()))["Properties"]["DistributionConfig"]
    api_behavior = next(
        b for b in dist_cfg["CacheBehaviors"] if b["PathPattern"] == "/api/*"
    )
    assert api_behavior["OriginRequestPolicyId"] == "b689b0a8-53d0-40ab-baf2-68738e2966ac"


def test_prod_agent_changelog_table_and_resource_policy(
    prod_templates: dict[str, Template],
) -> None:
    """DataStack provisions permanent AgentChangelogTable with area/kind GSIs and append/update resource policy."""
    data_tpl = prod_templates["paper-qa-prod-data"]
    data_tpl.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "TableName": "paper-qa-prod-agent-changelog",
            "BillingMode": "PAY_PER_REQUEST",
            "DeletionProtectionEnabled": True,
            "PointInTimeRecoverySpecification": {"PointInTimeRecoveryEnabled": True},
            "TimeToLiveSpecification": Match.absent(),
            "KeySchema": [
                {"AttributeName": "PK", "KeyType": "HASH"},
                {"AttributeName": "SK", "KeyType": "RANGE"},
            ],
            "GlobalSecondaryIndexes": Match.array_with(
                [
                    Match.object_like(
                        {
                            "IndexName": "GSI1",
                            "KeySchema": [
                                {"AttributeName": "GSI1PK", "KeyType": "HASH"},
                                {"AttributeName": "GSI1SK", "KeyType": "RANGE"},
                            ],
                        }
                    ),
                    Match.object_like(
                        {
                            "IndexName": "GSI2",
                            "KeySchema": [
                                {"AttributeName": "GSI2PK", "KeyType": "HASH"},
                                {"AttributeName": "GSI2SK", "KeyType": "RANGE"},
                            ],
                        }
                    ),
                ]
            ),
            "ResourcePolicy": {
                "PolicyDocument": {
                    "Statement": Match.array_with(
                        [
                            Match.object_like(
                                {
                                    "Sid": "AllowCodingAgentChangelogReadWrite",
                                    "Effect": "Allow",
                                    "Action": Match.array_with(
                                        [
                                            "dynamodb:PutItem",
                                            "dynamodb:UpdateItem",
                                            "dynamodb:GetItem",
                                            "dynamodb:Query",
                                        ]
                                    ),
                                }
                            )
                        ]
                    )
                }
            },
        },
    )
    tables = data_tpl.find_resources("AWS::DynamoDB::Table")
    changelog_tbl = next(
        t
        for t in tables.values()
        if t["Properties"].get("TableName") == "paper-qa-prod-agent-changelog"
    )
    stmt = changelog_tbl["Properties"]["ResourcePolicy"]["PolicyDocument"]["Statement"][0]
    assert "dynamodb:DeleteItem" not in stmt["Action"]
    assert "dynamodb:DeleteTable" not in stmt["Action"]
    assert data_tpl.find_outputs("AgentChangelogTableName")
    assert data_tpl.find_outputs("AgentChangelogTableArn")


def test_cloudfront_facts_share_behavior_and_frontend_bucket_wiring(
    prod_templates: dict[str, Template],
) -> None:
    """Verify /facts/* routes to BFF with public host preservation and BFF gets FRONTEND_S3_BUCKET."""
    edge_tpl = prod_templates["paper-qa-prod-edge"]

    bff_fns = edge_tpl.find_resources("AWS::Lambda::Function")
    bff_fn = next(
        fn for fn in bff_fns.values() if fn["Properties"].get("FunctionName") == "paper-qa-prod-bff"
    )
    bff_env = bff_fn["Properties"]["Environment"]["Variables"]
    assert "FRONTEND_S3_BUCKET" in bff_env

    edge_tpl.has_resource_properties(
        "AWS::CloudFront::Function",
        {"Name": "paper-qa-prod-preserve-host"},
    )

    dists = edge_tpl.find_resources("AWS::CloudFront::Distribution")
    dist_cfg = next(iter(dists.values()))["Properties"]["DistributionConfig"]
    facts_behavior = next(
        b for b in dist_cfg["CacheBehaviors"] if b["PathPattern"] == "/facts/*"
    )
    assert facts_behavior["OriginRequestPolicyId"] == "b689b0a8-53d0-40ab-baf2-68738e2966ac"
    assert facts_behavior["FunctionAssociations"][0]["EventType"] == "viewer-request"
    # Page and picture are cached at the edge; the picture's pattern must come before /api/*.
    paths = [b["PathPattern"] for b in dist_cfg["CacheBehaviors"]]
    assert paths.index("/api/feed/*/og-image.png") < paths.index("/api/*")
    image_behavior = dist_cfg["CacheBehaviors"][paths.index("/api/feed/*/og-image.png")]
    assert image_behavior["CachePolicyId"] == facts_behavior["CachePolicyId"]
    edge_tpl.resource_count_is("AWS::CloudFront::CachePolicy", 1)
    # Shared papers work like shared facts.
    paper_behavior = dist_cfg["CacheBehaviors"][paths.index("/paper/*")]
    assert {**paper_behavior, "PathPattern": ""} == {**facts_behavior, "PathPattern": ""}
    paper_image = paths.index("/api/public/papers/*/og-image.png")
    assert paper_image < paths.index("/api/*")
    assert dist_cfg["CacheBehaviors"][paper_image]["CachePolicyId"] == facts_behavior["CachePolicyId"]

    table = next(
        t["Properties"]
        for t in prod_templates["paper-qa-prod-data"].find_resources("AWS::DynamoDB::Table").values()
        if t["Properties"].get("TableName") == "paper-qa-prod-sessions"
    )
    assert "FactIdIndex" in [i["IndexName"] for i in table["GlobalSecondaryIndexes"]]
