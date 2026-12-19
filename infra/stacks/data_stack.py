from __future__ import annotations

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_opensearchservice as opensearch
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_sqs as sqs
from config import PlatformConfig
from constructs import Construct


class DataStack(Stack):
    """Amazon DynamoDB tables, S3 Papers bucket, optional SQS queue, and optional OpenSearch domain."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: PlatformConfig,
        vpc: ec2.IVpc | None = None,
        opensearch_sg: ec2.ISecurityGroup | None = None,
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
            CfnOutput(self, "IngestionQueueUrl", value=self.ingestion_queue.queue_url)
            CfnOutput(self, "IngestionQueueArn", value=self.ingestion_queue.queue_arn)

        self.opensearch_domain: opensearch.Domain | None = None
        self.opensearch_endpoint: str = ""
        self.opensearch_arn: str = ""
        if config.enable_opensearch and vpc is not None and opensearch_sg is not None:
            domain_name = f"{config.prefix}-search"[:28].rstrip("-").lower()
            private_subnets = vpc.select_subnets(
                subnet_type=ec2.SubnetType.PRIVATE_WITH_EGRESS,
                one_per_az=True,
            ).subnets
            if config.opensearch_data_nodes == 1:
                selected_subnets = private_subnets[:1]
                zone_awareness = opensearch.ZoneAwarenessConfig(enabled=False)
            else:
                az_count = (
                    3
                    if len(private_subnets) >= 3 and config.opensearch_data_nodes % 3 == 0
                    else min(2, len(private_subnets))
                )
                selected_subnets = private_subnets[:az_count]
                zone_awareness = opensearch.ZoneAwarenessConfig(
                    enabled=az_count > 1,
                    availability_zone_count=az_count if az_count > 1 else None,
                )

            self.opensearch_domain = opensearch.Domain(
                self,
                "HybridSearchDomain",
                domain_name=domain_name,
                version=opensearch.EngineVersion.OPENSEARCH_2_17,
                vpc=vpc,
                vpc_subnets=[ec2.SubnetSelection(subnets=selected_subnets)],
                security_groups=[opensearch_sg],
                capacity=opensearch.CapacityConfig(
                    data_nodes=config.opensearch_data_nodes,
                    data_node_instance_type=config.opensearch_instance_type,
                    multi_az_with_standby_enabled=False,
                ),
                ebs=opensearch.EbsOptions(
                    enabled=True,
                    volume_size=config.opensearch_volume_size_gb,
                    volume_type=ec2.EbsDeviceVolumeType.GP3,
                ),
                zone_awareness=zone_awareness,
                enforce_https=True,
                tls_security_policy=opensearch.TLSSecurityPolicy.TLS_1_2,
                node_to_node_encryption=True,
                encryption_at_rest=opensearch.EncryptionAtRestOptions(enabled=True),
                access_policies=[
                    iam.PolicyStatement(
                        sid="AllowAccountOpenSearchHttpAccess",
                        effect=iam.Effect.ALLOW,
                        principals=[iam.AccountRootPrincipal()],
                        actions=[
                            "es:ESHttpGet",
                            "es:ESHttpPost",
                            "es:ESHttpPut",
                            "es:ESHttpDelete",
                            "es:ESHttpHead",
                        ],
                        resources=[
                            f"arn:{self.partition}:es:{self.region}:{self.account}:domain/{domain_name}/*"
                        ],
                    )
                ],
                removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
            )
            self.opensearch_endpoint = f"https://{self.opensearch_domain.domain_endpoint}"
            self.opensearch_arn = self.opensearch_domain.domain_arn
            # Keep CDK cross-stack exports stable while consumer stacks switch off OpenSearch.
            self.export_value(self.opensearch_domain.domain_endpoint)
            self.export_value(self.opensearch_domain.domain_arn)
            CfnOutput(self, "OpenSearchDomainEndpoint", value=self.opensearch_endpoint)
            CfnOutput(self, "OpenSearchDomainArn", value=self.opensearch_arn)

        CfnOutput(self, "SessionsTableName", value=self.table.table_name)
        CfnOutput(self, "SessionsTableArn", value=self.table.table_arn)
        CfnOutput(self, "AgentStorageTableName", value=self.agent_storage_table_name)
        CfnOutput(self, "AgentStorageTableArn", value=self.agent_storage_table_arn)
        CfnOutput(self, "PapersBucketName", value=self.papers_bucket.bucket_name)
