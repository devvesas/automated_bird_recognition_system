"""
Azure SQL Database Query Executor
Executes SQL queries against Azure SQL Database
Supports both SQL authentication and EntraID (Azure AD) authentication
"""

import os
import pyodbc
from typing import Optional, List, Dict, Any
from azure.identity import DefaultAzureCredential
from keyvault_secrets import KeyVaultSecrets


class AzureSQLExecutor:
    """Executes SQL queries against Azure SQL Database"""
    
    def __init__(self, use_entra_id: bool = False):
        """
        Initialize database connection
        
        Args:
            use_entra_id: If True, use EntraID auth. If False, use SQL auth with Key Vault
        """
        self.use_entra_id = use_entra_id
        self.connection = None
        self.cursor = None
    
    def connect_with_sql_auth(self):
        """Connect using SQL authentication (credentials from env vars or Key Vault)"""
        
        # Try environment variables first
        server = os.getenv('DB_SERVER')
        database = os.getenv('DB_NAME')
        username = os.getenv('DB_USERNAME')
        password = os.getenv('DB_PASSWORD')
        
        # If not in env vars, try Key Vault
        if not all([server, database, username, password]):
            print("Loading credentials from Key Vault...")
            kv = KeyVaultSecrets()
            creds = kv.get_database_credentials()
            server = creds['server']
            database = creds['database']
            username = creds['username']
            password = creds['password']
        
        connection_string = (
            f"Driver={{ODBC Driver 18 for SQL Server}};"
            f"Server=tcp:{server},1433;"
            f"Database={database};"
            f"Uid={username};"
            f"Pwd={password};"
            f"Encrypt=yes;"
            f"TrustServerCertificate=no;"
            f"Connection Timeout=30;"
        )
        
        self.connection = pyodbc.connect(connection_string)
        self.cursor = self.connection.cursor()
        print(f"Connected to {database} on {server} using SQL authentication")
    
    def connect_with_entra_id(self):
        """Connect using EntraID (Azure AD) authentication"""
        
        server = os.getenv('DB_SERVER')
        database = os.getenv('DB_NAME')
        
        if not server or not database:
            kv = KeyVaultSecrets()
            creds = kv.get_database_credentials()
            server = creds['server']
            database = creds['database']
        
        # Get Azure AD token
        credential = DefaultAzureCredential()
        token = credential.get_token("https://database.windows.net/.default")
        
        # Convert token to bytes for ODBC connection
        token_bytes = token.token.encode('utf-16-le')
        token_struct = struct.pack(f'<I{len(token_bytes)}s', len(token_bytes), token_bytes)
        
        connection_string = (
            f"Driver={{ODBC Driver 18 for SQL Server}};"
            f"Server=tcp:{server},1433;"
            f"Database={database};"
            f"Encrypt=yes;"
            f"TrustServerCertificate=no;"
            f"Connection Timeout=30;"
        )
        
        # SQL_COPT_SS_ACCESS_TOKEN = 1256
        self.connection = pyodbc.connect(connection_string, attrs_before={1256: token_struct})
        self.cursor = self.connection.cursor()
        print(f"Connected to {database} on {server} using EntraID authentication")
    
    def connect(self):
        """Connect to database using configured authentication method"""
        if self.use_entra_id:
            self.connect_with_entra_id()
        else:
            self.connect_with_sql_auth()
    
    def execute_query(self, query: str, params: Optional[tuple] = None) -> List[Dict[str, Any]]:
        """
        Execute a SELECT query and return results
        
        Args:
            query: SQL query to execute
            params: Optional query parameters
            
        Returns:
            List of dictionaries containing query results
        """
        if not self.connection:
            self.connect()
        
        if params:
            self.cursor.execute(query, params)
        else:
            self.cursor.execute(query)
        
        # Get column names
        columns = [column[0] for column in self.cursor.description]
        
        # Fetch all rows and convert to list of dictionaries
        results = []
        for row in self.cursor.fetchall():
            results.append(dict(zip(columns, row)))
        
        return results
    
    def execute_non_query(self, query: str, params: Optional[tuple] = None) -> int:
        """
        Execute an INSERT, UPDATE, DELETE, or DDL statement
        
        Args:
            query: SQL query to execute
            params: Optional query parameters
            
        Returns:
            Number of rows affected
        """
        if not self.connection:
            self.connect()
        
        if params:
            self.cursor.execute(query, params)
        else:
            self.cursor.execute(query)
        
        self.connection.commit()
        return self.cursor.rowcount
    
    def execute_script_file(self, file_path: str) -> None:
        """
        Execute a SQL script file
        
        Args:
            file_path: Path to SQL file
        """
        if not self.connection:
            self.connect()
        
        with open(file_path, 'r', encoding='utf-8') as f:
            sql_script = f.read()
        
        # Split by GO statements (Azure SQL batch separator)
        batches = sql_script.split('GO')
        
        for i, batch in enumerate(batches):
            batch = batch.strip()
            if batch:
                try:
                    self.cursor.execute(batch)
                    self.connection.commit()
                    print(f"Batch {i+1} executed successfully")
                except Exception as e:
                    print(f"Error in batch {i+1}: {e}")
                    raise
    
    def close(self):
        """Close database connection"""
        if self.cursor:
            self.cursor.close()
        if self.connection:
            self.connection.close()
            print("Database connection closed")


def main():
    """Example usage: Create detections table"""
    
    # Option 1: Use SQL authentication (default)
    executor = AzureSQLExecutor(use_entra_id=False)
    
    # Option 2: Use EntraID authentication
    # executor = AzureSQLExecutor(use_entra_id=True)
    
    try:
        # Execute the table creation script
        print("Creating detections table...")
        executor.execute_script_file('setup_database.sql')
        print("Table created successfully!")
        
        # Example: Insert a test record
        # insert_query = """
        # INSERT INTO detections (class, confidence, feederID, imageName)
        # VALUES (?, ?, ?, ?)
        # """
        # executor.execute_non_query(insert_query, (
        #     1, 
        #     0.95, 
        #     'a1b2c3d4-e5f6-7890-abcd-ef1234567890',
        #     'a1b2c3d4_2026-01-21_detection.jpg'
        # ))
        
        # Example: Query detections
        # results = executor.execute_query("SELECT TOP 10 * FROM detections ORDER BY timestamp DESC")
        # for row in results:
        #     print(row)
        
    finally:
        executor.close()


if __name__ == "__main__":
    main()
