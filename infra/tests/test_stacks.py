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
            "enable_waf": True,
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
    data_tpl.resource_count_is("AWS::DynamoDB::Table", 2)
    data_tpl.resource_count_is("AWS::SQS::Queue", 2)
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
                    "NEMOTRON_EMBED_MODEL": "nvidia/nemotron-3.5-embed-1b",
                    "RERANKER_PROVIDER": "openrouter",
                    "RERANKER_MODEL_ID": "nvidia/nemotron-3.5-rerank-8b:free",
                    "RETRIEVAL_MODE": "hybrid",
                    "SANDBOX_BACKEND": "agentcore",
                    "SANDBOX_AGENTCORE_CODE_INTERPRETER_ID": "aws.codeinterpreter.v1",
                    "INGESTION_QUEUE_URL": Match.any_value(),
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
                    [Match.object_like({"Sid": "WorkerCatalogDedupRead", "Action": "dynamodb:GetItem"})]
                )
            }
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

    edge_tpl = prod_templates["paper-qa-prod-edge"]
    edge_tpl.resource_count_is("AWS::ElasticLoadBalancingV2::LoadBalancer", 1)
    edge_tpl.resource_count_is("AWS::ECS::Service", 1)
    edge_tpl.resource_count_is("AWS::WAFv2::WebACL", 1)
    edge_tpl.has_resource_properties(
        "AWS::WAFv2::WebACL",
        {
            "Rules": Match.array_with(
                [
                    Match.object_like({"Name": "AWSManagedRulesAmazonIpReputationList"}),
                    Match.object_like({"Name": "BlockScannerPaths"}),
                ]
            )
        },
    )
    edge_tpl.resource_count_is("AWS::CloudFront::Distribution", 1)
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
                                    {"Name": "RERANKER_BUDGET_MS", "Value": "800"},
                                    {"Name": "AUTO_CRAWL_REFERENCES", "Value": "true"},
                                    {"Name": "CRAWL_MAX_DEPTH", "Value": "3"},
                                    {"Name": "CRAWL_MAX_PAPERS", "Value": "150"},
                                    {"Name": "CRAWL_MAX_REFS_PER_PAPER", "Value": "25"},
                                    Match.object_like({"Name": "INGESTION_QUEUE_URL"}),
                                ]
                            )
                        }
                    )
                ]
            )
        },
    )


def test_cdk_json_preserves_prod_cloudfront_auth_and_cors_origins(
    prod_templates: dict[str, Template],
) -> None:
    """Ensure infra/cdk.json keeps the production CloudFront origin in Cognito & S3 CORS."""
    prod_templates["paper-qa-prod-auth"].has_resource_properties(
        "AWS::Cognito::UserPoolClient",
        {
            "CallbackURLs": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"]),
            "LogoutURLs": Match.array_with(["https://d2ul6zs0y8ad0a.cloudfront.net"]),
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


def test_edge_hardening_and_headless_mode_toggles() -> None:
    """Verify optional CloudFront origin-verify + prefix list lockdown and headless mode toggle."""
    hardened = build_app(
        context={
            "project_name": "paper-qa",
            "environment": "prod",
            "enable_frontend": True,
            "enable_alb": True,
            "enable_waf": True,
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
