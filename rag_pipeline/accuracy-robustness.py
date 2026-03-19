import os
import ssl
import certifi
import urllib.request
import urllib.error
from typing import Optional, Any


# EU AI Act Article 15 - Security Requirements
# This module ensures proper SSL certificate verification for all HTTPS connections
# Compliance: Removes SSL verification bypass and implements secure certificate handling


class SecureSSLContext:
    """
    EU AI Act Art. 15 Compliance: Secure SSL Context Manager
    Ensures all SSL/TLS connections use proper certificate verification
    """
    
    @staticmethod
    def get_verified_ssl_context() -> ssl.SSLContext:
        """
        Create and return a properly configured SSL context with certificate verification.
        
        Returns:
            ssl.SSLContext: SSL context with certificate verification enabled
        """
        ssl_context = ssl.create_default_context(cafile=certifi.where())
        ssl_context.check_hostname = True
        ssl_context.verify_mode = ssl.CERT_REQUIRED
        return ssl_context
    
    @staticmethod
    def urlopen_secure(url: str, timeout: Optional[int] = None) -> Any:
        """
        Perform secure HTTPS request with proper certificate verification.
        
        Args:
            url: The URL to open
            timeout: Optional timeout in seconds
            
        Returns:
            urllib response object
            
        Raises:
            urllib.error.URLError: If certificate verification fails or connection error occurs
        """
        ssl_context = SecureSSLContext.get_verified_ssl_context()
        
        try:
            if timeout:
                response = urllib.request.urlopen(url, context=ssl_context, timeout=timeout)
            else:
                response = urllib.request.urlopen(url, context=ssl_context)
            return response
        except urllib.error.URLError as e:
            raise urllib.error.URLError(
                f"Secure connection failed for {url}. Certificate verification required per EU AI Act Art. 15: {str(e)}"
            ) from e
        except ssl.SSLError as e:
            raise ssl.SSLError(
                f"SSL certificate verification failed for {url} per EU AI Act Art. 15: {str(e)}"
            ) from e


def configure_secure_urllib() -> None:
    """
    Configure urllib to use secure SSL certificate verification globally.
    
    EU AI Act Art. 15 Compliance: Ensures all urllib operations verify SSL certificates
    """
    ssl_context = SecureSSLContext.get_verified_ssl_context()
    https_handler = urllib.request.HTTPSHandler(context=ssl_context)
    opener = urllib.request.build_opener(https_handler)
    urllib.request.install_opener(opener)


def get_secure_request(url: str, timeout: Optional[int] = 10) -> str:
    """
    Retrieve content from URL with secure SSL certificate verification.
    
    Args:
        url: The URL to retrieve
        timeout: Timeout in seconds (default: 10)
        
    Returns:
        str: The response content as string
        
    Raises:
        urllib.error.URLError: If connection or certificate verification fails
    """
    response = SecureSSLContext.urlopen_secure(url, timeout=timeout)
    content = response.read().decode('utf-8')
    response.close()
    return content


# Initialize secure urllib configuration on module import
configure_secure_urllib()
