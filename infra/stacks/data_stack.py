from __future__ import annotations

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_iam as iam
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_sqs as sqs
from config import PlatformConfig
from constructs import Construct


class DataStack(Stack):
    """Amazon DynamoDB tables, S3 Papers bucket, and optional SQS queue."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: PlatformConfig,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # Existing PK/SK table retained for execution traces (GSI1 + expires_at TTL).
        self.table = dynamodb.Table(
            self,
            "SessionsTable",
            table_name=f"{config.prefix}-sessions",
            partition_key=dynamodb.Attribute(name="PK", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="SK", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            encryption=dynamodb.TableEncryption.AWS_MANAGED,
            time_to_live_attribute="expires_at",
            point_in_time_recovery_specification=dynamodb.PointInTimeRecoverySpecification(
                point_in_time_recovery_enabled=config.is_prod,
            ),
            deletion_protection=config.is_prod,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
        )

        self.table.add_global_secondary_index(
            index_name="GSI1",
            partition_key=dynamodb.Attribute(name="GSI1PK", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="GSI1SK", type=dynamodb.AttributeType.STRING),
            projection_type=dynamodb.ProjectionType.ALL,
        )
        # Finds one fact by its ID, so a shared link does not read every stored fact.
        self.table.add_global_secondary_index(
            index_name="FactIdIndex",
            partition_key=dynamodb.Attribute(name="fact_id", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="PK", type=dynamodb.AttributeType.STRING),
            projection_type=dynamodb.ProjectionType.KEYS_ONLY,
        )

        # Dedicated strands-dynamodb-storage table (lowercase pk/sk + DynamoDB native vector index)
        # backing paper catalog/raw docs (with S3 offload), DynamoDBMemoryStore vector search,
        # and Strands SnapshotSessionManager sessions.
        self.agent_storage_table_name = f"{config.prefix}-agent-storage"
        self.agent_storage_table = dynamodb.CfnTable(
            self,
            "AgentStorageTable",
            table_name=self.agent_storage_table_name,
            billing_mode="PAY_PER_REQUEST",
            attribute_definitions=[
                dynamodb.CfnTable.AttributeDefinitionProperty(
                    attribute_name="pk", attribute_type="S"
                ),
                dynamodb.CfnTable.AttributeDefinitionProperty(
                    attribute_name="sk", attribute_type="S"
                ),
            ],
            key_schema=[
                dynamodb.CfnTable.KeySchemaProperty(attribute_name="pk", key_type="HASH"),
                dynamodb.CfnTable.KeySchemaProperty(attribute_name="sk", key_type="RANGE"),
            ],
            time_to_live_specification=dynamodb.CfnTable.TimeToLiveSpecificationProperty(
                attribute_name="expireAt",
                enabled=True,
            ),
            sse_specification=dynamodb.CfnTable.SSESpecificationProperty(
                sse_enabled=True,
            ),
            point_in_time_recovery_specification=dynamodb.CfnTable.PointInTimeRecoverySpecificationProperty(
                point_in_time_recovery_enabled=config.is_prod,
            ),
            deletion_protection_enabled=config.is_prod,
            vector_indexes=[
                dynamodb.CfnTable.VectorIndexProperty(
                    index_name=config.vector_index_name,
                    vector_attribute=dynamodb.CfnTable.VectorAttributeProperty(
                        attribute_name="vector",
                    ),
                    search_schema=[
                        dynamodb.CfnTable.SearchSchemaElementProperty(
                            attribute_name="pk",
                            search_schema_element_type="HASH",
                        )
                    ],
                    projection=dynamodb.CfnTable.ProjectionProperty(
                        projection_type="ALL",
                    ),
                    dimensions=config.embedding_dimensions,
                    distance_function="COSINE",
                )
            ],
        )
        self.agent_storage_table.apply_removal_policy(
            RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY
        )
        self.agent_storage_table_arn = self.agent_storage_table.attr_arn

        cors_origins = list(config.cors_allowed_origins or config.auth_callback_urls) or ["*"]
        self.papers_bucket = s3.Bucket(
            self,
            "PapersBucket",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            versioned=config.is_prod,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
            auto_delete_objects=not config.is_prod,
            cors=[
                s3.CorsRule(
                    allowed_methods=[
                        s3.HttpMethods.PUT,
                        s3.HttpMethods.GET,
                        s3.HttpMethods.HEAD,
                    ],
                    allowed_origins=cors_origins,
                    allowed_headers=["Content-Type", "Authorization", "x-amz-*"],
                    exposed_headers=["ETag"],
                    max_age=3000,
                )
            ],
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="ExpireStagedUploads",
                    prefix="staging/",
                    expiration=Duration.days(1),
                )
            ],
        )

        self.ingestion_dlq: sqs.Queue | None = None
        self.ingestion_queue: sqs.Queue | None = None
        self.reference_crawl_queue: sqs.Queue | None = None
        if config.enable_async_ingestion:
            self.ingestion_dlq = sqs.Queue(
                self,
                "IngestionDlq",
                queue_name=f"{config.prefix}-ingestion-dlq",
                encryption=sqs.QueueEncryption.SQS_MANAGED,
                enforce_ssl=True,
                retention_period=Duration.days(14),
                removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
            )
            self.ingestion_queue = sqs.Queue(
                self,
                "IngestionQueue",
                queue_name=f"{config.prefix}-ingestion-queue",
                encryption=sqs.QueueEncryption.SQS_MANAGED,
                enforce_ssl=True,
                visibility_timeout=Duration.minutes(6),
                retention_period=Duration.days(4),
                dead_letter_queue=sqs.DeadLetterQueue(
                    max_receive_count=3,
                    queue=self.ingestion_dlq,
                ),
                removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
            )
            self.reference_crawl_queue = sqs.Queue(
                self,
                "ReferenceCrawlQueue",
                queue_name=f"{config.prefix}-reference-crawl-queue",
                encryption=sqs.QueueEncryption.SQS_MANAGED,
                enforce_ssl=True,
                visibility_timeout=Duration.minutes(6),
                retention_period=Duration.days(14),
                dead_letter_queue=sqs.DeadLetterQueue(
                    max_receive_count=3,
                    queue=self.ingestion_dlq,
                ),
                removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
            )
            CfnOutput(self, "IngestionQueueUrl", value=self.ingestion_queue.queue_url)
            CfnOutput(self, "IngestionQueueArn", value=self.ingestion_queue.queue_arn)
            CfnOutput(
                self,
                "ReferenceCrawlQueueUrl",
                value=self.reference_crawl_queue.queue_url,
            )
            CfnOutput(
                self,
                "ReferenceCrawlQueueArn",
                value=self.reference_crawl_queue.queue_arn,
            )

        # Permanent coding-agent changelog & resolved-issue history table (off GitHub).
        # PK="ENTRY", SK="<iso-ts>#<entry_id>" for chronological timeline;
        # GSI1 (AREA#<area>) and GSI2 (KIND#<kind>) for fast component/type lookups.
        self.agent_changelog_table_name = f"{config.prefix}-agent-changelog"
        changelog_resource_policy: iam.PolicyDocument | None = None
        if config.agent_changelog_writer_principals:
            writer_principals = [
                iam.ArnPrincipal(
                    p if p.startswith("arn:") else f"arn:{self.partition}:iam::{self.account}:{p.lstrip('/')}"
                )
                for p in config.agent_changelog_writer_principals
            ]
            changelog_table_arn = self.format_arn(
                service="dynamodb",
                resource="table",
                resource_name=self.agent_changelog_table_name,
            )
            changelog_index_arn = self.format_arn(
                service="dynamodb",
                resource="table",
                resource_name=f"{self.agent_changelog_table_name}/index/*",
            )
            changelog_resource_policy = iam.PolicyDocument(
                statements=[
                    iam.PolicyStatement(
                        sid="AllowCodingAgentChangelogReadWrite",
                        effect=iam.Effect.ALLOW,
                        principals=writer_principals,
                        actions=[
                            "dynamodb:PutItem",
                            "dynamodb:UpdateItem",
                            "dynamodb:GetItem",
                            "dynamodb:BatchGetItem",
                            "dynamodb:BatchWriteItem",
                            "dynamodb:Query",
                            "dynamodb:Scan",
                            "dynamodb:DescribeTable",
                        ],
                        resources=[changelog_table_arn, changelog_index_arn],
                    )
                ]
            )

        self.agent_changelog_table = dynamodb.Table(
            self,
            "AgentChangelogTable",
            table_name=self.agent_changelog_table_name,
            partition_key=dynamodb.Attribute(name="PK", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="SK", type=dynamodb.AttributeType.STRING),
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            encryption=dynamodb.TableEncryption.AWS_MANAGED,
            point_in_time_recovery_specification=dynamodb.PointInTimeRecoverySpecification(
                point_in_time_recovery_enabled=config.is_prod,
            ),
            deletion_protection=config.is_prod,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
            resource_policy=changelog_resource_policy,
        )
        self.agent_changelog_table.add_global_secondary_index(
            index_name="GSI1",
            partition_key=dynamodb.Attribute(name="GSI1PK", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="GSI1SK", type=dynamodb.AttributeType.STRING),
            projection_type=dynamodb.ProjectionType.ALL,
        )
        self.agent_changelog_table.add_global_secondary_index(
            index_name="GSI2",
            partition_key=dynamodb.Attribute(name="GSI2PK", type=dynamodb.AttributeType.STRING),
            sort_key=dynamodb.Attribute(name="GSI2SK", type=dynamodb.AttributeType.STRING),
            projection_type=dynamodb.ProjectionType.ALL,
        )

        CfnOutput(self, "SessionsTableName", value=self.table.table_name)
        CfnOutput(self, "SessionsTableArn", value=self.table.table_arn)
        CfnOutput(self, "AgentStorageTableName", value=self.agent_storage_table_name)
        CfnOutput(self, "AgentStorageTableArn", value=self.agent_storage_table_arn)
        CfnOutput(self, "AgentChangelogTableName", value=self.agent_changelog_table.table_name)
        CfnOutput(self, "AgentChangelogTableArn", value=self.agent_changelog_table.table_arn)
        CfnOutput(self, "PapersBucketName", value=self.papers_bucket.bucket_name)
