from __future__ import annotations

from aws_cdk import CfnOutput, Duration, RemovalPolicy, Stack
from aws_cdk import aws_cognito as cognito
from config import PlatformConfig
from constructs import Construct


class AuthStack(Stack):
    """Amazon Cognito User Pool and OAuth 2.0 Client for Frontend and AgentCore JWT auth."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        config: PlatformConfig,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)

        self.user_pool = cognito.UserPool(
            self,
            "UserPool",
            user_pool_name=f"{config.prefix}-users",
            self_sign_up_enabled=True,
            sign_in_aliases=cognito.SignInAliases(email=True),
            auto_verify=cognito.AutoVerifiedAttrs(email=True),
            keep_original=cognito.KeepOriginalAttrs(email=True),
            standard_attributes=cognito.StandardAttributes(
                email=cognito.StandardAttribute(required=True, mutable=True),
            ),
            password_policy=cognito.PasswordPolicy(
                min_length=12,
                require_lowercase=True,
                require_uppercase=True,
                require_digits=True,
                require_symbols=True,
                temp_password_validity=Duration.days(3),
            ),
            mfa=cognito.Mfa.OPTIONAL,
            mfa_second_factor=cognito.MfaSecondFactor(sms=False, otp=True),
            account_recovery=cognito.AccountRecovery.EMAIL_ONLY,
            deletion_protection=config.is_prod,
            removal_policy=RemovalPolicy.RETAIN if config.is_prod else RemovalPolicy.DESTROY,
        )

        self.web_client = self.user_pool.add_client(
            "WebAppClient",
            user_pool_client_name=f"{config.prefix}-web-client",
            generate_secret=False,
            auth_flows=cognito.AuthFlow(user_srp=True),
            o_auth=cognito.OAuthSettings(
                flows=cognito.OAuthFlows(authorization_code_grant=True),
                scopes=[
                    cognito.OAuthScope.OPENID,
                    cognito.OAuthScope.EMAIL,
                    cognito.OAuthScope.PROFILE,
                    cognito.OAuthScope.COGNITO_ADMIN,
                ],
                callback_urls=list(config.auth_callback_urls),
                logout_urls=list(config.auth_logout_urls),
            ),
            access_token_validity=Duration.hours(1),
            id_token_validity=Duration.hours(1),
            refresh_token_validity=Duration.days(30),
            prevent_user_existence_errors=True,
        )

        self.user_pool_domain = self.user_pool.add_domain(
            "CognitoDomain",
            cognito_domain=cognito.CognitoDomainOptions(
                domain_prefix=f"{config.prefix}-auth-{self.account}"[:63].lower(),
            ),
        )

        self.oidc_discovery_url = (
            f"https://cognito-idp.{self.region}.amazonaws.com/"
            f"{self.user_pool.user_pool_id}/.well-known/openid-configuration"
        )

        self.admin_group = cognito.CfnUserPoolGroup(
            self,
            "AdminGroup",
            group_name="admin",
            user_pool_id=self.user_pool.user_pool_id,
            description="Platform administrators with access to the internal operations console",
        )

        # Keep cross-stack exports stable regardless of whether AgentCoreStack uses
        # CustomJWT (headless mode) or IAM SigV4 (behind the Edge BFF), preventing
        # CloudFormation "Cannot delete export ... as it is in use" rollbacks.
        self.export_value(self.user_pool.user_pool_id)
        self.export_value(self.web_client.user_pool_client_id)

        CfnOutput(self, "UserPoolId", value=self.user_pool.user_pool_id)
        CfnOutput(self, "WebClientId", value=self.web_client.user_pool_client_id)
        CfnOutput(self, "OidcDiscoveryUrl", value=self.oidc_discovery_url)
        CfnOutput(self, "CognitoDomainPrefix", value=self.user_pool_domain.domain_name)
