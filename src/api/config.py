import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    PREFECT_API_KEY: str = os.getenv("PREFECT_API_KEY", "")
    PREFECT_ACCOUNT_ID: str = os.getenv("PREFECT_ACCOUNT_ID", "")
    PREFECT_WORKSPACE_ID: str = os.getenv("PREFECT_WORKSPACE_ID", "")
    PREFECT_FLOW_ID: str = os.getenv("PREFECT_FLOW_ID", "")
    PREFECT_DEPLOYMENT_ID: str = os.getenv("PREFECT_DEPLOYMENT_ID", "")

    BASE_URL: str = "https://api.prefect.cloud/api"

    @property
    def workspace_base_url(self) -> str:
        return (
            f"{self.BASE_URL}/accounts/{self.PREFECT_ACCOUNT_ID}"
            f"/workspaces/{self.PREFECT_WORKSPACE_ID}"
        )

    @property
    def auth_headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.PREFECT_API_KEY}",
            "Content-Type": "application/json",
        }

    def validate(self) -> None:
        missing = [
            key
            for key in ("PREFECT_API_KEY", "PREFECT_ACCOUNT_ID", "PREFECT_WORKSPACE_ID")
            if not getattr(self, key)
        ]
        if missing:
            raise EnvironmentError(
                f"Missing required Prefect Cloud env vars: {', '.join(missing)}. "
                "Add them to your .env file."
            )


settings = Settings()