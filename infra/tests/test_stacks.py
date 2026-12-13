"""AWS CDK stack synthesis assertion tests."""

from __future__ import annotations

import sys
from pathlib import Path

import aws_cdk as cdk
from aws_cdk.assertions import Match, Template

INFRA_DIR = Path(__file__).resolve().parents[1]
if str(INFRA_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_DIR))

from platform_app import build_app  # noqa: E402

TEST_ENV = cdk.Environment(account="123456789012", region="us-east-1")
TEST_AGENT_IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/paper-qa-agent:v1"
TEST_BFF_IMAGE = "123456789012.dkr.ecr.us-east-1.amazonaws.com/paper-qa-bff:v1"


def test_full_stack_synthesis_with_papers_bucket() -> None:
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "prod",
            "enable_frontend": True,
            "enable_alb": True,
            "enable_waf": True,
            "enable_agentcore_memory": True,
            "enable_agentcore_gateway": False,
            "enable_vpc_endpoints": True,
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
            "auth_callback_urls": ["https://papers.example.com"],
            "auth_logout_urls": ["https://papers.example.com"],
        },
        env=TEST_ENV,
    )

    stacks = {stack.stack_name: stack for stack in app.node.children}
    assert set(stacks.keys()) == {
        "paper-qa-prod-network",
        "paper-qa-prod-auth",
        "paper-qa-prod-data",
        "paper-qa-prod-agentcore",
        "paper-qa-prod-edge",
    }

    data_tpl = Template.from_stack(stacks["paper-qa-prod-data"])
    data_tpl.resource_count_is("AWS::DynamoDB::Table", 2)
    data_tpl.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "TableName": "paper-qa-prod-agent-storage",
            "BillingMode": "PAY_PER_REQUEST",
            "KeySchema": [
                {"AttributeName": "pk", "KeyType": "HASH"},
                {"AttributeName": "sk", "KeyType": "RANGE"},
            ],
            "TimeToLiveSpecification": {
                "AttributeName": "expireAt",
                "Enabled": True,
            },
            "VectorIndexes": [
                {
                    "IndexName": "vector_index",
                    "VectorAttribute": {"AttributeName": "vector"},
                    "SearchSchema": [
                        {"AttributeName": "pk", "SearchSchemaElementType": "HASH"}
                    ],
                    "Projection": {"ProjectionType": "ALL"},
                    "Dimensions": 2048,
                    "DistanceFunction": "COSINE",
                }
            ],
        },
    )
    data_tpl.resource_count_is("AWS::S3::Bucket", 1)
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

    ac_tpl = Template.from_stack(stacks["paper-qa-prod-agentcore"])
    ac_tpl.has_resource_properties(
        "AWS::BedrockAgentCore::Runtime",
        {
            "ProtocolConfiguration": "HTTP",
            "NetworkConfiguration": Match.object_like({"NetworkMode": "VPC"}),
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
                    "NEMOTRON_EMBED_MODEL": "google/gemini-embedding-2",
                    "NEMOTRON_API_KEY_SECRET_ARN": "prod_openrouter_api_key_research_papers",
                    "RERANKER_PROVIDER": "openrouter",
                    "RERANKER_URL": "https://openrouter.ai/api/v1/rerank",
                    "RERANKER_MODEL_ID": "nvidia/nemotron-3.5-rerank-8b:free",
                    "RETRIEVAL_MODE": "hybrid",
                    "BM25_CANDIDATES": "20",
                    "ENABLE_NOTEBOOK": "true",
                    "ENABLE_PYTHON_REPL": "true",
                    "SANDBOX_BACKEND": "agentcore",
                    "SANDBOX_AGENTCORE_CODE_INTERPRETER_ID": "aws.codeinterpreter.v1",
                }
            ),
        },
    )
    ac_tpl.has_output(
        "NemotronApiKeySecretName",
        {"Value": "prod_openrouter_api_key_research_papers"},
    )
    ac_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "AgentStorageVectorSearch",
                                "Action": "dynamodb:SearchVectors",
                            }
                        )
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
    ac_tpl.resource_count_is("AWS::BedrockAgentCore::Memory", 1)

    edge_tpl = Template.from_stack(stacks["paper-qa-prod-edge"])
    edge_tpl.resource_count_is("AWS::ElasticLoadBalancingV2::LoadBalancer", 1)
    edge_tpl.resource_count_is("AWS::ECS::Service", 1)
    edge_tpl.resource_count_is("AWS::WAFv2::WebACL", 1)
    edge_tpl.resource_count_is("AWS::CloudFront::Distribution", 1)
    edge_tpl.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "BffAgentStorageVectorSearch",
                                "Action": "dynamodb:SearchVectors",
                            }
                        )
                    ]
                )
            }
        },
    )


def test_headless_mode_omits_edge_stack() -> None:
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "dev",
            "enable_frontend": False,
            "enable_alb": False,
            "enable_waf": False,
            "enable_agentcore_memory": False,
            "agentcore_network_mode": "PUBLIC",
            "agent_image_uri": TEST_AGENT_IMAGE,
        },
        env=TEST_ENV,
    )

    stacks = {stack.stack_name: stack for stack in app.node.children}
    assert "paper-qa-dev-edge" not in stacks
    assert "paper-qa-dev-agentcore" in stacks
    ac_tpl = Template.from_stack(stacks["paper-qa-dev-agentcore"])
    ac_tpl.has_resource_properties(
        "AWS::BedrockAgentCore::Runtime",
        {
            "AuthorizerConfiguration": Match.object_like(
                {"CustomJWTAuthorizer": Match.object_like({})}
            )
        },
    )


def test_hardened_defaults_and_async_sqs_ingestion() -> None:
    """Verify default AgentCoreMemory is disabled, SQS ingestion queue is provisioned in prod,
    and BFF receives Cognito JWT, search engine, rerank budget, and origin verify settings.
    """
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "prod",
            "enable_frontend": True,
            "enable_alb": True,
            "enable_waf": True,
            "enable_async_ingestion": True,
            "search_engine_backend": "qdrant",
            "search_engine_url": "http://qdrant.internal:6333",
            "origin_verify_secret": "cf-origin-secret-token",
            "cloudfront_prefix_list_id": "pl-3b927c52",
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
            "auth_callback_urls": ["https://papers.example.com"],
            "auth_logout_urls": ["https://papers.example.com"],
        },
        env=TEST_ENV,
    )
    stacks = {stack.stack_name: stack for stack in app.node.children}

    # NetworkStack restricts ALB ingress to CloudFront managed prefix list when configured
    net_tpl = Template.from_stack(stacks["paper-qa-prod-network"])
    net_tpl.has_resource_properties(
        "AWS::EC2::SecurityGroupIngress",
        {
            "FromPort": 80,
            "ToPort": 80,
            "IpProtocol": "tcp",
            "SourcePrefixListId": "pl-3b927c52",
        },
    )

    # AgentCoreMemory is off by default (no unused paid resource)
    ac_tpl = Template.from_stack(stacks["paper-qa-prod-agentcore"])
    ac_tpl.resource_count_is("AWS::BedrockAgentCore::Memory", 0)
    ac_tpl.has_resource_properties(
        "AWS::BedrockAgentCore::Runtime",
        {
            "EnvironmentVariables": Match.object_like(
                {
                    "SEARCH_ENGINE_BACKEND": "qdrant",
                    "SEARCH_ENGINE_URL": "http://qdrant.internal:6333",
                    "RERANKER_BUDGET_MS": "1200",
                }
            )
        },
    )
    # BatchIngestionWorker Lambda is wired to SQS with MaximumConcurrency=10 and partial batch failures
    ac_tpl.has_resource_properties(
        "AWS::Lambda::Function",
        {
            "FunctionName": "paper-qa-prod-batch-ingestion-worker",
            "Runtime": "python3.12",
            "Handler": "ingestion_worker.handler",
            "Timeout": 300,
            "MemorySize": 256,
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

    # DataStack creates SQS ingestion queue + DLQ and removes unused DynamoDB stream
    data_tpl = Template.from_stack(stacks["paper-qa-prod-data"])
    data_tpl.resource_count_is("AWS::SQS::Queue", 2)
    data_tpl.has_resource_properties(
        "AWS::DynamoDB::Table",
        {
            "TableName": "paper-qa-prod-sessions",
            "StreamSpecification": Match.absent(),
        },
    )

    # EdgeStack passes Cognito Pool/Client IDs, SQS queue URL, and CloudFront X-Origin-Verify
    edge_tpl = Template.from_stack(stacks["paper-qa-prod-edge"])
    edge_tpl.has_resource_properties(
        "AWS::ElasticLoadBalancingV2::Listener",
        {
            "DefaultActions": [
                Match.object_like(
                    {
                        "Type": "fixed-response",
                        "FixedResponseConfig": Match.object_like({"StatusCode": "403"}),
                    }
                )
            ]
        },
    )
    edge_tpl.has_resource_properties(
        "AWS::ElasticLoadBalancingV2::ListenerRule",
        {
            "Priority": 10,
            "Conditions": Match.array_with(
                [
                    {"Field": "path-pattern", "PathPatternConfig": {"Values": ["/api/*"]}},
                    {
                        "Field": "http-header",
                        "HttpHeaderConfig": {
                            "HttpHeaderName": "X-Origin-Verify",
                            "Values": ["cf-origin-secret-token"],
                        },
                    },
                ]
            ),
        },
    )
    edge_tpl.has_resource_properties(
        "AWS::ECS::TaskDefinition",
        {
            "ContainerDefinitions": Match.array_with(
                [
                    Match.object_like(
                        {
                            "Environment": Match.array_with(
                                [
                                    Match.object_like({"Name": "COGNITO_USER_POOL_ID"}),
                                    {"Name": "SEARCH_ENGINE_BACKEND", "Value": "qdrant"},
                                    {"Name": "ORIGIN_VERIFY_SECRET", "Value": "cf-origin-secret-token"},
                                    Match.object_like({"Name": "INGESTION_QUEUE_URL"}),
                                ]
                            )
                        }
                    )
                ]
            )
        },
    )


def test_cdk_json_preserves_prod_cloudfront_auth_and_cors_origins() -> None:
    """Ensure infra/cdk.json keeps the production CloudFront origin in Cognito & S3 CORS."""
    import json

    cdk_json = json.loads((INFRA_DIR / "cdk.json").read_text(encoding="utf-8"))
    context = {
        **cdk_json["context"],
        "environment": "prod",
        "agent_image_uri": TEST_AGENT_IMAGE,
        "bff_image_uri": TEST_BFF_IMAGE,
    }
    app = build_app(context=context, env=TEST_ENV)
    stacks = {stack.stack_name: stack for stack in app.node.children}

    auth_tpl = Template.from_stack(stacks["paper-qa-prod-auth"])
    auth_tpl.has_resource_properties(
        "AWS::Cognito::UserPoolClient",
        {
            "CallbackURLs": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"]),
            "LogoutURLs": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"]),
        },
    )

    data_tpl = Template.from_stack(stacks["paper-qa-prod-data"])
    data_tpl.has_resource_properties(
        "AWS::S3::Bucket",
        {
            "CorsConfiguration": {
                "CorsRules": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "AllowedOrigins": Match.array_with(
                                    ["https://d2ul6zs0y8ad0a.cloudfront.net"]
                                )
                            }
                        )
                    ]
                )
            }
        },
    )


def test_agentcore_runtime_env_vars_stay_within_aws_50_limit() -> None:
    """AWS::BedrockAgentCore::Runtime enforces a hard maximum of 50 EnvironmentVariables."""
    app = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "prod",
            "search_engine_backend": "qdrant",
            "search_engine_url": "http://qdrant.internal:6333",
            "nemotron_secret_name": "prod_openrouter_api_key_research_papers",
            "nemotron_sagemaker_endpoint": "nemotron-embed-endpoint",
            "agent_image_uri": TEST_AGENT_IMAGE,
            "bff_image_uri": TEST_BFF_IMAGE,
            "auth_callback_urls": ["https://papers.example.com"],
            "auth_logout_urls": ["https://papers.example.com"],
        },
        env=TEST_ENV,
    )
    stacks = {stack.stack_name: stack for stack in app.node.children}
    ac_tpl = Template.from_stack(stacks["paper-qa-prod-agentcore"])
    runtimes = ac_tpl.find_resources("AWS::BedrockAgentCore::Runtime")
    assert len(runtimes) == 1
    runtime_props = next(iter(runtimes.values()))["Properties"]
    env_vars = runtime_props["EnvironmentVariables"]
    assert len(env_vars) <= 50, (
        f"AWS::BedrockAgentCore::Runtime allows at most 50 EnvironmentVariables, got {len(env_vars)}"
    )

