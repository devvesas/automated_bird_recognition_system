"""
Azure Key Vault Secret Retrieval Utility
Retrieves database credentials and other secrets from Azure Key Vault
Uses Azure Default Credential for authentication (EntraID/Azure AD)
"""

import os
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient


class KeyVaultSecrets:
    """Manages retrieval of secrets from Azure Key Vault"""
    
    def __init__(self, vault_url: str = None):
        """
        Initialize Key Vault client
        
        Args:
            vault_url: Azure Key Vault URL (defaults to environment variable)
        """
        self.vault_url = vault_url or os.getenv(
            'AZURE_KEY_VAULT_URL'
        )
        
        # Use DefaultAzureCredential for flexible authentication
        # Works with: Azure CLI, Managed Identity, Environment Variables, etc.
        self.credential = DefaultAzureCredential()
        self.client = SecretClient(vault_url=self.vault_url, credential=self.credential)
    
    def get_secret(self, secret_name: str) -> str:
        """
        Retrieve a single secret from Key Vault
        
        Args:
            secret_name: Name of the secret to retrieve
            
        Returns:
            Secret value as string
        """
        try:
            secret = self.client.get_secret(secret_name)
            return secret.value
        except Exception as e:
            print(f"Error retrieving secret '{secret_name}': {e}")
            raise
    
    def get_database_credentials(self) -> dict:
        """
        Retrieve database admin credentials from Key Vault
        
        Returns:
            Dictionary with database connection information
        """
        return {
            'server': self.get_secret('db-server'),
            'database': self.get_secret('db-name'),
            'username': self.get_secret('db-admin-login'),
            'password': self.get_secret('db-admin-password')
        }
    
    def get_readonly_credentials(self) -> dict:
        """
        Retrieve read-only user credentials from Key Vault
        
        Returns:
            Dictionary with read-only user credentials
        """
        return {
            'username': self.get_secret('db-read-only-user-name'),
            'password': self.get_secret('db-read-only-user-password')
        }
    
    def get_write_credentials(self) -> dict:
        """
        Retrieve write user credentials from Key Vault
        
        Returns:
            Dictionary with write user credentials
        """
        return {
            'username': self.get_secret('db-write-user-name'),
            'password': self.get_secret('db-write-user-password')
        }
    
    def set_secret(self, secret_name: str, secret_value: str) -> None:
        """
        Store a secret in Key Vault
        
        Args:
            secret_name: Name of the secret
            secret_value: Value to store
        """
        try:
            self.client.set_secret(secret_name, secret_value)
            print(f"Secret '{secret_name}' stored successfully in Key Vault")
        except Exception as e:
            print(f"Error storing secret '{secret_name}': {e}")
            raise


def main():
    """Example usage of Key Vault secrets retrieval"""
    
    # Initialize Key Vault client
    kv = KeyVaultSecrets()
    
    # Retrieve database credentials
    print("Retrieving database credentials...")
    db_creds = kv.get_database_credentials()
    print(f"Server: {db_creds['server']}")
    print(f"Database: {db_creds['database']}")
    print(f"Username: {db_creds['username']}")
    print("Password: [HIDDEN]")
    
    # Example: Retrieve a specific secret
    # secret_value = kv.get_secret('my-secret-name')
    

if __name__ == "__main__":
    main()
