"""
Create Read-Only User for Azure SQL Database
Generates a secure password, creates the user, and stores credentials in Key Vault
"""

import os
import secrets
import string
import pyodbc
from keyvault_secrets import KeyVaultSecrets


def generate_password(length: int = 24) -> str:
    """
    Generate a secure random password
    
    Args:
        length: Password length (default 24 characters)
        
    Returns:
        Secure random password
    """
    # Define character sets
    lowercase = string.ascii_lowercase
    uppercase = string.ascii_uppercase
    digits = string.digits
    special = "!@#$%^&*-_=+"
    
    # Ensure password has at least one of each type
    password = [
        secrets.choice(lowercase),
        secrets.choice(uppercase),
        secrets.choice(digits),
        secrets.choice(special)
    ]
    
    # Fill the rest with random characters
    all_chars = lowercase + uppercase + digits + special
    password += [secrets.choice(all_chars) for _ in range(length - 4)]
    
    # Shuffle to avoid predictable pattern
    secrets.SystemRandom().shuffle(password)
    
    return ''.join(password)


def create_readonly_user(username: str, password: str, server: str, database: str, 
                         admin_user: str, admin_password: str) -> None:
    """
    Create read-only user in Azure SQL Database
    
    Args:
        username: Username for read-only user
        password: Password for read-only user
        server: Database server
        database: Database name
        admin_user: Admin username
        admin_password: Admin password
    """
    
    print(f"Creating read-only user: {username}")
    
    # Step 1: Create login on master database
    print("Step 1: Creating login on master database...")
    master_conn_string = (
        f"Driver={{ODBC Driver 18 for SQL Server}};"
        f"Server=tcp:{server},1433;"
        f"Database=master;"
        f"Uid={admin_user};"
        f"Pwd={admin_password};"
        f"Encrypt=yes;"
        f"TrustServerCertificate=no;"
        f"Connection Timeout=30;"
    )
    
    try:
        conn = pyodbc.connect(master_conn_string)
        cursor = conn.cursor()
        
        # Check if login exists
        check_login = f"SELECT name FROM sys.sql_logins WHERE name = '{username}'"
        cursor.execute(check_login)
        if cursor.fetchone():
            print(f"Login {username} already exists, dropping it first...")
            cursor.execute(f"DROP LOGIN [{username}]")
            conn.commit()
        
        # Create login
        create_login_sql = f"CREATE LOGIN [{username}] WITH PASSWORD = '{password}'"
        cursor.execute(create_login_sql)
        conn.commit()
        print(f"Login {username} created successfully")
        
        cursor.close()
        conn.close()
        
    except Exception as e:
        print(f"Error creating login: {e}")
        raise
    
    # Step 2: Create user in target database and grant permissions
    print(f"Step 2: Creating user in database {database}...")
    db_conn_string = (
        f"Driver={{ODBC Driver 18 for SQL Server}};"
        f"Server=tcp:{server},1433;"
        f"Database={database};"
        f"Uid={admin_user};"
        f"Pwd={admin_password};"
        f"Encrypt=yes;"
        f"TrustServerCertificate=no;"
        f"Connection Timeout=30;"
    )
    
    try:
        conn = pyodbc.connect(db_conn_string)
        cursor = conn.cursor()
        
        # Check if user exists
        check_user = f"SELECT name FROM sys.database_principals WHERE name = '{username}'"
        cursor.execute(check_user)
        if cursor.fetchone():
            print(f"User {username} already exists, dropping it first...")
            cursor.execute(f"DROP USER [{username}]")
            conn.commit()
        
        # Create user
        create_user_sql = f"CREATE USER [{username}] FOR LOGIN [{username}]"
        cursor.execute(create_user_sql)
        conn.commit()
        print(f"User {username} created successfully")
        
        # Grant read-only permissions
        cursor.execute(f"ALTER ROLE db_datareader ADD MEMBER [{username}]")
        conn.commit()
        print(f"Granted db_datareader role to {username}")
        
        cursor.execute(f"GRANT CONNECT TO [{username}]")
        conn.commit()
        print(f"Granted CONNECT permission to {username}")
        
        cursor.execute(f"GRANT VIEW DEFINITION TO [{username}]")
        conn.commit()
        print(f"Granted VIEW DEFINITION permission to {username}")
        
        cursor.close()
        conn.close()
        
        print(f"Read-only user {username} created successfully!")
        
    except Exception as e:
        print(f"Error creating user: {e}")
        raise


def main():
    """Main function to create read-only user and store credentials"""
    
    # Configuration
    readonly_username = "db-read-only-user"
    
    # Generate secure password
    readonly_password = generate_password(24)
    
    print("=" * 60)
    print("READ-ONLY USER CREDENTIALS")
    print("=" * 60)
    print(f"Username: {readonly_username}")
    print(f"Password: {readonly_password}")
    print("=" * 60)
    print("\n⚠️  IMPORTANT: Save these credentials securely!")
    print("They will be stored in Key Vault but displayed here for reference.\n")
    
    # Get admin credentials from Key Vault
    print("Retrieving admin credentials from Key Vault...")
    kv = KeyVaultSecrets()
    admin_creds = kv.get_database_credentials()
    
    server = admin_creds['server']
    database = admin_creds['database']
    admin_user = admin_creds['username']
    admin_password = admin_creds['password']
    
    # Create the read-only user
    try:
        create_readonly_user(
            username=readonly_username,
            password=readonly_password,
            server=server,
            database=database,
            admin_user=admin_user,
            admin_password=admin_password
        )
        
        # Store credentials in Key Vault
        print("\nStoring credentials in Key Vault...")
        kv.set_secret('db-read-only-user-name', readonly_username)
        kv.set_secret('db-read-only-user-password', readonly_password)
        
        print("\n✅ Read-only user setup completed successfully!")
        print(f"Credentials stored in Key Vault as:")
        print(f"  - db-read-only-user-name")
        print(f"  - db-read-only-user-password")
        
    except Exception as e:
        print(f"\n❌ Error during setup: {e}")
        raise


if __name__ == "__main__":
    main()
