"""
Create Write User for Azure SQL Database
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


def create_write_user(username: str, password: str, server: str, database: str, 
                      admin_user: str, admin_password: str) -> None:
    """
    Create write user in Azure SQL Database
    
    Args:
        username: Username for write user
        password: Password for write user
        server: Database server
        database: Database name
        admin_user: Admin username
        admin_password: Admin password
    """
    
    print(f"Creating write user: {username}")
    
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
        
        # Grant read permissions
        cursor.execute(f"ALTER ROLE db_datareader ADD MEMBER [{username}]")
        conn.commit()
        print(f"Granted db_datareader role to {username}")
        
        # Grant write permissions
        cursor.execute(f"ALTER ROLE db_datawriter ADD MEMBER [{username}]")
        conn.commit()
        print(f"Granted db_datawriter role to {username}")
        
        # Grant CONNECT permission
        cursor.execute(f"GRANT CONNECT TO [{username}]")
        conn.commit()
        print(f"Granted CONNECT permission to {username}")
        
        # Grant EXECUTE permission (for stored procedures)
        cursor.execute(f"GRANT EXECUTE TO [{username}]")
        conn.commit()
        print(f"Granted EXECUTE permission to {username}")
        
        # Grant explicit EXECUTE on MergeDetectionsFromStaging if it exists
        check_proc = "SELECT * FROM sys.objects WHERE type = 'P' AND name = 'MergeDetectionsFromStaging'"
        cursor.execute(check_proc)
        if cursor.fetchone():
            cursor.execute(f"GRANT EXECUTE ON dbo.MergeDetectionsFromStaging TO [{username}]")
            conn.commit()
            print(f"Granted EXECUTE on MergeDetectionsFromStaging to {username}")
        
        # Grant VIEW DEFINITION permission
        cursor.execute(f"GRANT VIEW DEFINITION TO [{username}]")
        conn.commit()
        print(f"Granted VIEW DEFINITION permission to {username}")
        
        # Grant explicit permissions on detectionsStaging if it exists
        check_staging = "SELECT * FROM sys.objects WHERE type = 'U' AND name = 'detectionsStaging'"
        cursor.execute(check_staging)
        if cursor.fetchone():
            cursor.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON dbo.detectionsStaging TO [{username}]")
            conn.commit()
            print(f"Granted permissions on detectionsStaging to {username}")
        else:
            print(f"Note: detectionsStaging table doesn't exist yet")
        
        # Grant SELECT on detections table if it exists (for verification)
        check_detections = "SELECT * FROM sys.objects WHERE type = 'U' AND name = 'detections'"
        cursor.execute(check_detections)
        if cursor.fetchone():
            cursor.execute(f"GRANT SELECT ON dbo.detections TO [{username}]")
            conn.commit()
            print(f"Granted SELECT on detections to {username}")
        
        cursor.close()
        conn.close()
        
        print(f"Write user {username} created successfully!")
        
    except Exception as e:
        print(f"Error creating user: {e}")
        raise


def main():
    """Main function to create write user and store credentials"""
    
    # Configuration
    write_username = "db-write-user"
    
    # Generate secure password
    write_password = generate_password(24)
    
    print("=" * 60)
    print("WRITE USER CREDENTIALS")
    print("=" * 60)
    print(f"Username: {write_username}")
    print(f"Password: {write_password}")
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
    
    # Create the write user
    try:
        create_write_user(
            username=write_username,
            password=write_password,
            server=server,
            database=database,
            admin_user=admin_user,
            admin_password=admin_password
        )
        
        # Store credentials in Key Vault
        print("\nStoring credentials in Key Vault...")
        kv.set_secret('db-write-user-name', write_username)
        kv.set_secret('db-write-user-password', write_password)
        
        print("\n✅ Write user setup completed successfully!")
        print(f"Credentials stored in Key Vault as:")
        print(f"  - db-write-user-name")
        print(f"  - db-write-user-password")
        print(f"\nPermissions granted:")
        print(f"  - db_datareader (SELECT)")
        print(f"  - db_datawriter (INSERT, UPDATE, DELETE)")
        print(f"  - EXECUTE (all stored procedures)")
        print(f"  - VIEW DEFINITION")
        
        # Check if MergeDetectionsFromStaging exists
        kv_check = KeyVaultSecrets()
        admin_creds_check = kv_check.get_database_credentials()
        check_conn = pyodbc.connect(
            f"Driver={{ODBC Driver 18 for SQL Server}};"
            f"Server=tcp:{admin_creds_check['server']},1433;"
            f"Database={admin_creds_check['database']};"
            f"Uid={admin_creds_check['username']};"
            f"Pwd={admin_creds_check['password']};"
            f"Encrypt=yes;"
            f"TrustServerCertificate=no;"
        )
        check_cursor = check_conn.cursor()
        check_cursor.execute("SELECT COUNT(*) FROM sys.objects WHERE type = 'P' AND name = 'MergeDetectionsFromStaging'")
        proc_exists = check_cursor.fetchone()[0] > 0
        check_cursor.close()
        check_conn.close()
        
        if proc_exists:
            print(f"\n✅ Can execute MergeDetectionsFromStaging stored procedure")
        else:
            print(f"\nℹ️  Note: MergeDetectionsFromStaging doesn't exist yet")
            print(f"   Run the migration script, then re-run this script to grant permissions")
        
    except Exception as e:
        print(f"\n❌ Error during setup: {e}")
        raise


if __name__ == "__main__":
    main()
