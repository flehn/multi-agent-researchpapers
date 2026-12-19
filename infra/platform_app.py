from __future__ import annotations

import os
import sys
from pathlib import Path

import aws_cdk as cdk

INFRA_DIR = Path(__file__).resolve().parent
if str(INFRA_DIR) not in sys.path:
    sys.path.insert(0, str(INFRA_DIR))

from config import PlatformConfig  # noqa: E402
from stacks.agentcore_stack import AgentCoreStack  # noqa: E402
from stacks.auth_stack import AuthStack  # noqa: E402
from stacks.data_stack import DataStack  # noqa: E402
from stacks.edge_stack import EdgeStack  # noqa: E402
from stacks.network_stack import NetworkStack  # noqa: E402


def build_app(
    context: dict | None = None,
    env: cdk.Environment | None = None,
) -> cdk.App:
    app = cdk.App(context=context)
    config = PlatformConfig.from_context(app)

    resolved_env = env
    if resolved_env is None:
        account = os.getenv("CDK_DEFAULT_ACCOUNT")
        region = os.getenv("CDK_DEFAULT_REGION") or os.getenv("AWS_REGION")
        if account or region:
            resolved_env = cdk.Environment(account=account, region=region)

    network = NetworkStack(app, f"{config.prefix}-network", config=config, env=resolved_env)
    auth = AuthStack(app, f"{config.prefix}-auth", config=config, env=resolved_env)
    data = DataStack(
        app,
        f"{config.prefix}-data",
        config=config,
        vpc=network.vpc,
        opensearch_sg=network.opensearch_sg,
        env=resolved_env,
    )

    pass_opensearch = config.search_engine_backend == "opensearch"
    wired_opensearch_endpoint = data.opensearch_endpoint if pass_opensearch else ""
    wired_opensearch_arn = data.opensearch_arn if pass_opensearch else ""

    agentcore = AgentCoreStack(
        app,
        f"{config.prefix}-agentcore",
        config=config,
        vpc=network.vpc,
        agentcore_sg=network.agentcore_sg,
        sessions_table=data.table,
        agent_storage_table_name=data.agent_storage_table_name,
        agent_storage_table_arn=data.agent_storage_table_arn,
        papers_bucket=data.papers_bucket,
        oidc_discovery_url=auth.oidc_discovery_url,
        allowed_client_ids=[auth.web_client.user_pool_client_id],
        ingestion_queue=data.ingestion_queue,
        opensearch_endpoint=wired_opensearch_endpoint,
        opensearch_arn=wired_opensearch_arn,
        env=resolved_env,
    )

    if config.enable_alb or config.enable_frontend:
        EdgeStack(
            app,
            f"{config.prefix}-edge",
            config=config,
            vpc=network.vpc,
            alb_sg=network.alb_sg,
            bff_sg=network.bff_sg,
            sessions_table=data.table,
            agent_storage_table_name=data.agent_storage_table_name,
            agent_storage_table_arn=data.agent_storage_table_arn,
            papers_bucket=data.papers_bucket,
            agent_runtime_arn=agentcore.runtime.attr_agent_runtime_arn,
            cognito_user_pool_id=auth.user_pool.user_pool_id,
            cognito_user_pool_arn=auth.user_pool.user_pool_arn,
            cognito_client_id=auth.web_client.user_pool_client_id,
            ingestion_queue=data.ingestion_queue,
            ingestion_dlq=data.ingestion_dlq,
            opensearch_endpoint=wired_opensearch_endpoint,
            opensearch_arn=wired_opensearch_arn,
            env=resolved_env,
        )

    cdk.Tags.of(app).add("Project", config.project_name)
    cdk.Tags.of(app).add("Environment", config.environment)
    cdk.Tags.of(app).add("ManagedBy", "aws-cdk")

    return app
