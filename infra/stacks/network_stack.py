from __future__ import annotations

from aws_cdk import CfnOutput, Stack
from aws_cdk import aws_ec2 as ec2
from config import PlatformConfig
from constructs import Construct


class NetworkStack(Stack):
    """Multi-AZ VPC with Gateway VPC Endpoints (DynamoDB, S3) and Security Groups."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: PlatformConfig,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        subnet_configuration = [
            ec2.SubnetConfiguration(
                name="public",
                subnet_type=ec2.SubnetType.PUBLIC,
                cidr_mask=24,
            ),
            ec2.SubnetConfiguration(
                name="private-egress",
                subnet_type=(
                    ec2.SubnetType.PRIVATE_WITH_EGRESS
                    if config.nat_gateways > 0
                    else ec2.SubnetType.PRIVATE_ISOLATED
                ),
                cidr_mask=24,
                # Reserve the legacy private-egress CIDR range (10.0.3-5.0/24) when nat_gateways=0
                # so existing isolated subnets keep 10.0.6-8.0/24 without CIDR collision.
                reserved=config.nat_gateways == 0,
            ),
            ec2.SubnetConfiguration(
                name="isolated",
                subnet_type=ec2.SubnetType.PRIVATE_ISOLATED,
                cidr_mask=24,
            ),
        ]

        self.vpc = ec2.Vpc(
            self,
            "PlatformVpc",
            vpc_name=f"{config.prefix}-vpc",
            max_azs=config.max_azs,
            nat_gateways=config.nat_gateways,
            subnet_configuration=subnet_configuration,
        )

        self.vpc.add_gateway_endpoint(
            "DynamoDbEndpoint",
            service=ec2.GatewayVpcEndpointAwsService.DYNAMODB,
        )
        self.vpc.add_gateway_endpoint(
            "S3Endpoint",
            service=ec2.GatewayVpcEndpointAwsService.S3,
        )

        if config.enable_vpc_endpoints:
            for endpoint_id, service in [
                ("BedrockRuntimeEndpoint", ec2.InterfaceVpcEndpointAwsService.BEDROCK_RUNTIME),
                ("EcrApiEndpoint", ec2.InterfaceVpcEndpointAwsService.ECR),
                ("EcrDockerEndpoint", ec2.InterfaceVpcEndpointAwsService.ECR_DOCKER),
                ("CloudWatchLogsEndpoint", ec2.InterfaceVpcEndpointAwsService.CLOUDWATCH_LOGS),
            ]:
                self.vpc.add_interface_endpoint(
                    endpoint_id,
                    service=service,
                    private_dns_enabled=True,
                )

        self.agentcore_sg = ec2.SecurityGroup(
            self,
            "AgentCoreSecurityGroup",
            vpc=self.vpc,
            security_group_name=f"{config.prefix}-agentcore-sg",
            description="Security group for Amazon Bedrock AgentCore Runtime ENIs",
            allow_all_outbound=True,
        )

        self.alb_sg = ec2.SecurityGroup(
            self,
            "AlbSecurityGroup",
            vpc=self.vpc,
            security_group_name=f"{config.prefix}-alb-sg",
            description="Security group for internet-facing Application Load Balancer",
            allow_all_outbound=True,
        )
        ingress_peer = (
            ec2.Peer.prefix_list(config.cloudfront_prefix_list_id)
            if config.cloudfront_prefix_list_id
            else ec2.Peer.any_ipv4()
        )
        ingress_source = "CloudFront origin-facing prefix list" if config.cloudfront_prefix_list_id else "public"
        self.alb_sg.add_ingress_rule(
            ingress_peer,
            ec2.Port.tcp(80),
            f"Allow HTTP ingress from {ingress_source}",
        )
        self.alb_sg.add_ingress_rule(
            ingress_peer,
            ec2.Port.tcp(443),
            f"Allow HTTPS ingress from {ingress_source}",
        )

        self.bff_sg = ec2.SecurityGroup(
            self,
            "BffSecurityGroup",
            vpc=self.vpc,
            security_group_name=f"{config.prefix}-bff-sg",
            description="Security group for ECS Fargate Edge BFF tasks",
            allow_all_outbound=True,
        )
        self.bff_sg.add_ingress_rule(
            self.alb_sg,
            ec2.Port.tcp(8080),
            "Allow HTTP 8080 ingress from Application Load Balancer",
        )

        # Retain legacy VPC/SG cross-stack exports during Phase 1 so AgentCore (PUBLIC)
        # and Edge (Lambda Function URL) can release their imports first; removed in Phase 2
        # alongside nat_gateways=0.
        if config.nat_gateways > 0:
            self.export_value(self.agentcore_sg.security_group_id)
            self.export_value(self.alb_sg.security_group_id)
            self.export_value(self.bff_sg.security_group_id)
            self.export_value(self.vpc.vpc_id)
            for subnet in self.vpc.private_subnets:
                self.export_value(subnet.subnet_id)
            for subnet in self.vpc.public_subnets:
                self.export_value(subnet.subnet_id)

        CfnOutput(self, "VpcId", value=self.vpc.vpc_id)
        CfnOutput(self, "BffSecurityGroupId", value=self.bff_sg.security_group_id)
