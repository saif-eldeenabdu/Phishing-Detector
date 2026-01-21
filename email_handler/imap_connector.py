"""
IMAP Email Connector for Phishing Detection System
====================================================
PhD Dissertation Implementation

This module handles connecting to email servers via IMAP protocol to
fetch real emails for phishing analysis.

SECURITY CONSIDERATIONS:
------------------------
1. This system is designed for LOCAL EXECUTION ONLY
2. Email credentials are NEVER stored permanently
3. Credentials are held in memory only during the session
4. For Gmail, users should use App Passwords (not main password)
5. All connections use SSL/TLS encryption (port 993)
6. This is for ACADEMIC RESEARCH purposes only

IMAP Protocol Reference:
------------------------
RFC 3501: Internet Message Access Protocol - Version 4rev1
https://tools.ietf.org/html/rfc3501

Author: PhD Research Project
Purpose: Academic research - Secure email fetching for phishing detection
"""

import imaplib
import email
from email.header import decode_header
from email.utils import parsedate_to_datetime
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import re
import ssl


@dataclass
class EmailMessage:
    """
    Data class representing a parsed email message.
    
    Attributes:
        message_id (str): Unique identifier for the email
        date (datetime): Date the email was sent
        sender (str): Email address of the sender
        sender_name (str): Display name of the sender
        subject (str): Email subject line
        body_text (str): Plain text body content
        body_html (str): HTML body content
        preview (str): Short preview of the email body
    """
    message_id: str
    date: datetime
    sender: str
    sender_name: str
    subject: str
    body_text: str
    body_html: str
    preview: str = field(default="")
    
    def __post_init__(self):
        """Generate preview if not provided."""
        if not self.preview:
            # Use plain text body for preview, fallback to HTML stripped
            text = self.body_text if self.body_text else self._strip_html(self.body_html)
            # Clean up whitespace and limit length
            text = ' '.join(text.split())
            self.preview = text[:150] + "..." if len(text) > 150 else text
    
    @staticmethod
    def _strip_html(html: str) -> str:
        """Remove HTML tags from text."""
        if not html:
            return ""
        # Remove HTML tags
        clean = re.sub(r'<[^>]+>', ' ', html)
        # Remove extra whitespace
        clean = ' '.join(clean.split())
        return clean
    
    def get_combined_text(self) -> str:
        """
        Get combined text for ML analysis.
        
        Combines subject and body text for feature extraction.
        """
        body = self.body_text if self.body_text else self._strip_html(self.body_html)
        return f"{self.subject} {body}"


class IMAPConnector:
    """
    IMAP Email Connector for fetching real emails.
    
    This class provides secure IMAP access to email accounts for
    retrieving emails to analyze for phishing detection.
    
    SECURITY NOTES:
    ---------------
    - Uses SSL/TLS encryption for all connections
    - Credentials are not stored on disk
    - Designed for local, academic use only
    - For Gmail: Enable 2FA and use App Password
    
    Usage:
        connector = IMAPConnector()
        if connector.connect("user@gmail.com", "app_password"):
            emails = connector.fetch_emails(limit=20)
            connector.disconnect()
    
    Supported Servers:
        - Gmail (imap.gmail.com)
        - Outlook/Hotmail (imap-mail.outlook.com)
        - Yahoo (imap.mail.yahoo.com)
        - iCloud (imap.mail.me.com)
        - Custom IMAP servers
    
    Attributes:
        connection (imaplib.IMAP4_SSL): IMAP connection object
        email_address (str): Connected email address
    """
    
    # Default IMAP servers for common providers
    IMAP_SERVERS = {
        'gmail.com': 'imap.gmail.com',
        'googlemail.com': 'imap.gmail.com',
        'outlook.com': 'imap-mail.outlook.com',
        'hotmail.com': 'imap-mail.outlook.com',
        'live.com': 'imap-mail.outlook.com',
        'yahoo.com': 'imap.mail.yahoo.com',
        'icloud.com': 'imap.mail.me.com',
        'me.com': 'imap.mail.me.com'
    }
    
    DEFAULT_PORT = 993  # SSL/TLS port
    
    def __init__(self):
        """Initialize the IMAP connector."""
        self.connection: Optional[imaplib.IMAP4_SSL] = None
        self.email_address: Optional[str] = None
        self._is_connected = False
    
    def _get_imap_server(self, email_address: str) -> str:
        """
        Determine IMAP server from email domain.
        
        Parameters:
            email_address (str): User's email address
            
        Returns:
            str: IMAP server hostname
        """
        domain = email_address.split('@')[-1].lower()
        return self.IMAP_SERVERS.get(domain, f"imap.{domain}")
    
    def connect(
        self,
        email_address: str,
        password: str,
        imap_server: Optional[str] = None,
        port: int = 993
    ) -> Tuple[bool, str]:
        """
        Connect to the email server via IMAP.
        
        SECURITY:
        - Connection uses SSL/TLS encryption
        - Password is only used for authentication, not stored
        - For Gmail, use App Password (requires 2FA enabled)
        
        Parameters:
            email_address (str): Email address (username)
            password (str): Email password or App Password
            imap_server (str, optional): IMAP server address
            port (int): IMAP port (default: 993 for SSL)
            
        Returns:
            Tuple[bool, str]: (success, message)
        """
        try:
            # Determine IMAP server if not provided
            if imap_server is None:
                imap_server = self._get_imap_server(email_address)
            
            # Create SSL context for secure connection
            # SECURITY: All data is encrypted in transit
            ssl_context = ssl.create_default_context()
            
            # Connect to IMAP server with SSL
            # RFC 3501: IMAP4rev1 protocol
            self.connection = imaplib.IMAP4_SSL(
                host=imap_server,
                port=port,
                ssl_context=ssl_context
            )
            
            # Authenticate
            # SECURITY: Credentials sent over encrypted connection
            self.connection.login(email_address, password)
            
            self.email_address = email_address
            self._is_connected = True
            
            return True, f"Successfully connected to {imap_server}"
            
        except imaplib.IMAP4.error as e:
            error_msg = str(e)
            if 'AUTHENTICATIONFAILED' in error_msg.upper():
                return False, ("Authentication failed. For Gmail, please use an "
                             "App Password (requires 2FA enabled).")
            return False, f"IMAP error: {error_msg}"
            
        except Exception as e:
            return False, f"Connection error: {str(e)}"
    
    def disconnect(self) -> None:
        """
        Safely disconnect from the email server.
        
        Always call this method when done fetching emails.
        """
        if self.connection:
            try:
                self.connection.close()
                self.connection.logout()
            except Exception:
                pass  # Ignore errors during disconnect
            finally:
                self.connection = None
                self._is_connected = False
    
    def _decode_header_value(self, value: str) -> str:
        """
        Decode email header value (handles various encodings).
        
        Parameters:
            value: Raw header value
            
        Returns:
            str: Decoded header string
        """
        if not value:
            return ""
        
        decoded_parts = []
        for part, encoding in decode_header(value):
            if isinstance(part, bytes):
                try:
                    decoded_parts.append(part.decode(encoding or 'utf-8', errors='replace'))
                except Exception:
                    decoded_parts.append(part.decode('utf-8', errors='replace'))
            else:
                decoded_parts.append(str(part))
        
        return ' '.join(decoded_parts)
    
    def _parse_email(self, msg_data: bytes) -> Optional[EmailMessage]:
        """
        Parse raw email data into EmailMessage object.
        
        Extracts:
        - Date
        - Sender (From)
        - Subject
        - Body (HTML and plain text)
        
        Parameters:
            msg_data (bytes): Raw email data
            
        Returns:
            Optional[EmailMessage]: Parsed email or None if parsing fails
        """
        try:
            msg = email.message_from_bytes(msg_data)
            
            # Extract Message-ID
            message_id = msg.get('Message-ID', str(hash(msg_data)))
            
            # Extract and parse date
            date_str = msg.get('Date', '')
            try:
                date = parsedate_to_datetime(date_str)
            except Exception:
                date = datetime.now()
            
            # Extract sender
            from_raw = msg.get('From', '')
            from_decoded = self._decode_header_value(from_raw)
            
            # Parse sender name and email
            sender_match = re.match(r'(.+?)\s*<(.+?)>', from_decoded)
            if sender_match:
                sender_name = sender_match.group(1).strip('" ')
                sender = sender_match.group(2)
            else:
                sender_name = ""
                sender = from_decoded.strip('<>')
            
            # Extract subject
            subject_raw = msg.get('Subject', '(No Subject)')
            subject = self._decode_header_value(subject_raw)
            
            # Extract body
            body_text = ""
            body_html = ""
            
            if msg.is_multipart():
                for part in msg.walk():
                    content_type = part.get_content_type()
                    content_disposition = str(part.get('Content-Disposition', ''))
                    
                    # Skip attachments
                    if 'attachment' in content_disposition:
                        continue
                    
                    try:
                        payload = part.get_payload(decode=True)
                        if payload:
                            charset = part.get_content_charset() or 'utf-8'
                            decoded = payload.decode(charset, errors='replace')
                            
                            if content_type == 'text/plain':
                                body_text = decoded
                            elif content_type == 'text/html':
                                body_html = decoded
                    except Exception:
                        continue
            else:
                # Single part message
                try:
                    payload = msg.get_payload(decode=True)
                    if payload:
                        charset = msg.get_content_charset() or 'utf-8'
                        decoded = payload.decode(charset, errors='replace')
                        
                        if msg.get_content_type() == 'text/html':
                            body_html = decoded
                        else:
                            body_text = decoded
                except Exception:
                    body_text = str(msg.get_payload())
            
            return EmailMessage(
                message_id=message_id,
                date=date,
                sender=sender,
                sender_name=sender_name,
                subject=subject,
                body_text=body_text,
                body_html=body_html
            )
            
        except Exception as e:
            print(f"Error parsing email: {e}")
            return None
    
    def fetch_emails(
        self,
        folder: str = "INBOX",
        limit: int = 50,
        search_criteria: str = "ALL"
    ) -> List[EmailMessage]:
        """
        Fetch emails from the mailbox.
        
        Parameters:
            folder (str): Mailbox folder to fetch from (default: INBOX)
            limit (int): Maximum number of emails to fetch
            search_criteria (str): IMAP search criteria (default: ALL)
            
        Returns:
            List[EmailMessage]: List of parsed email messages
        """
        if not self._is_connected or not self.connection:
            raise RuntimeError("Not connected. Call connect() first.")
        
        emails = []
        
        try:
            # Select mailbox folder
            status, _ = self.connection.select(folder, readonly=True)
            if status != 'OK':
                raise RuntimeError(f"Could not select folder: {folder}")
            
            # Search for emails
            status, message_ids = self.connection.search(None, search_criteria)
            if status != 'OK':
                return emails
            
            # Get list of message IDs
            id_list = message_ids[0].split()
            
            # Fetch most recent emails (reverse order)
            id_list = id_list[-limit:] if limit else id_list
            id_list = id_list[::-1]  # Most recent first
            
            for msg_id in id_list:
                try:
                    # Fetch email data
                    # RFC822 fetches the complete message
                    status, data = self.connection.fetch(msg_id, '(RFC822)')
                    if status != 'OK':
                        continue
                    
                    # Extract raw message data
                    raw_email = None
                    for part in data:
                        if isinstance(part, tuple):
                            raw_email = part[1]
                            break
                    
                    if raw_email:
                        parsed = self._parse_email(raw_email)
                        if parsed:
                            emails.append(parsed)
                            
                except Exception as e:
                    print(f"Error fetching email {msg_id}: {e}")
                    continue
            
            return emails
            
        except Exception as e:
            print(f"Error fetching emails: {e}")
            return emails
    
    def get_folder_list(self) -> List[str]:
        """
        Get list of available mailbox folders.
        
        Returns:
            List[str]: List of folder names
        """
        if not self._is_connected or not self.connection:
            return []
        
        try:
            status, folders = self.connection.list()
            if status != 'OK':
                return []
            
            folder_names = []
            for folder in folders:
                # Parse folder name from response
                match = re.search(r'"([^"]+)"$|(\S+)$', folder.decode())
                if match:
                    folder_names.append(match.group(1) or match.group(2))
            
            return folder_names
            
        except Exception:
            return []


# =============================================================================
# GMAIL APP PASSWORD INSTRUCTIONS
# =============================================================================
"""
GMAIL SETUP INSTRUCTIONS:
-------------------------
Gmail requires an "App Password" for third-party applications.
Standard Gmail passwords will NOT work with IMAP.

Steps to create an App Password:
1. Enable 2-Factor Authentication (2FA) on your Google account:
   - Go to https://myaccount.google.com/security
   - Under "Signing in to Google", click "2-Step Verification"
   - Follow the setup process

2. Generate an App Password:
   - Go to https://myaccount.google.com/apppasswords
   - Select "Mail" as the app
   - Select your device type
   - Click "Generate"
   - Copy the 16-character password (spaces included)

3. Enable IMAP in Gmail:
   - Go to Gmail Settings (gear icon)
   - Click "See all settings"
   - Go to "Forwarding and POP/IMAP" tab
   - Under IMAP access, select "Enable IMAP"
   - Save changes

4. Use the generated App Password in this application instead of
   your regular Gmail password.

SECURITY NOTE:
App passwords can be revoked at any time from your Google account
security settings. Revoke the password if it's no longer needed.
"""
