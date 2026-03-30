"""
Test script for email notifications.
Tests SMTP configuration and sends a test email.
"""

import sys
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import configparser


def test_notifications():
    """Test email notification system."""
    print("=" * 60)
    print("BirdCamera - Email Notification Test")
    print("=" * 60)
    
    # Load configuration
    config_path = 'config.ini'
    if not os.path.exists(config_path):
        print(f"\n✗ Configuration file not found: {config_path}")
        print("Please copy config.template.ini to config.ini and configure it.")
        return False
    
    print(f"\n1. Loading configuration from {config_path}...")
    config = configparser.ConfigParser()
    config.read(config_path)
    
    # Get SMTP settings
    smtp_server = config.get('notifications', 'smtp_server', fallback='').strip()
    smtp_port = config.getint('notifications', 'smtp_port', fallback=0)
    smtp_user = config.get('notifications', 'smtp_user', fallback='').strip()
    smtp_password = config.get('notifications', 'smtp_password', fallback='').strip()
    recipient_emails = config.get('notifications', 'recipient_emails', fallback='').strip()
    
    if not all([smtp_server, smtp_port, smtp_user, smtp_password, recipient_emails]):
        print("   ✗ FAILED: SMTP settings incomplete in config.ini")
        print("   Please configure all notification settings")
        return False
    
    print(f"   ✓ SMTP settings loaded")
    print(f"   Server: {smtp_server}:{smtp_port}")
    print(f"   User: {smtp_user}")
    print(f"   Recipients: {recipient_emails}")
    
    # Parse recipient emails
    recipients = [e.strip() for e in recipient_emails.split(',')]
    
    # Test SMTP connection
    print(f"\n2. Testing SMTP connection to {smtp_server}:{smtp_port}...")
    try:
        server = smtplib.SMTP(smtp_server, smtp_port, timeout=10)
        print("   ✓ Connected to SMTP server")
    except Exception as e:
        print(f"   ✗ FAILED: Could not connect to SMTP server")
        print(f"   Error: {e}")
        return False
    
    # Test STARTTLS
    print("\n3. Testing STARTTLS encryption...")
    try:
        server.starttls()
        print("   ✓ STARTTLS successful")
    except Exception as e:
        print(f"   ✗ FAILED: STARTTLS failed")
        print(f"   Error: {e}")
        server.quit()
        return False
    
    # Test authentication
    print("\n4. Testing SMTP authentication...")
    try:
        server.login(smtp_user, smtp_password)
        print("   ✓ Authentication successful")
    except Exception as e:
        print(f"   ✗ FAILED: Authentication failed")
        print(f"   Error: {e}")
        print("\n   Common issues:")
        print("   - Incorrect username or password")
        print("   - For Gmail: Use an 'App Password' if 2FA is enabled")
        print("   - Account may require 'Less secure app access' enabled")
        server.quit()
        return False
    
    # Send test email
    print("\n5. Sending test email...")
    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = smtp_user
        msg['To'] = ', '.join(recipients)
        msg['Subject'] = "BirdCamera - Test Notification"
        
        body = f"""BirdCamera Test Notification

This is a test email from your BirdCamera system.

If you receive this message, your email notification system is configured correctly.

Configuration Details:
  SMTP Server: {smtp_server}:{smtp_port}
  From: {smtp_user}
  To: {', '.join(recipients)}
  
Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

The BirdCamera system will send notifications for:
  - Upload failures (after threshold)
  - Disk space warnings
  
No action is required. This is an automated test message.
"""
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Send message
        server.send_message(msg)
        print(f"   ✓ Test email sent successfully")
        
    except Exception as e:
        print(f"   ✗ FAILED: Could not send email")
        print(f"   Error: {e}")
        server.quit()
        return False
    
    # Close connection
    server.quit()
    
    print("\n" + "=" * 60)
    print("✓ All notification tests passed!")
    print("=" * 60)
    print(f"\nTest email sent to: {', '.join(recipients)}")
    print("Please check the recipient inbox(es) to verify delivery.")
    print("\nNote: Check spam/junk folders if email is not in inbox.")
    
    return True


if __name__ == '__main__':
    try:
        success = test_notifications()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
