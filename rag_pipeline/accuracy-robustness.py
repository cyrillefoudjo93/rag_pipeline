# EU AI Act Art. 15 — Accuracy, Robustness & Cybersecurity
# SSL Certificate Verification Compliance Module
# 
# This module ensures proper SSL/TLS certificate verification is enforced
# throughout the application, addressing security vulnerabilities that could
# compromise the robustness and cybersecurity of AI systems as required by
# Article 15 of the EU AI Act.
#
# COMPLIANCE FIX: Removes SSL verification bypass and implements secure
# certificate handling with system default verification.

import ssl
import urllib.request
import urllib.error
from typing import Optional


def get_secure_ssl_context() -> ssl.SSLContext:
    """
    Create and return a secure SSL context with proper certificate verification.
    
    This function ensures that SSL/TLS connections verify certificates against
    the system's trusted certificate store, preventing man-in-the-middle attacks
    and ensuring the robustness required by EU AI Act Article 15.
    
    Returns:
        ssl.SSLContext: A properly configured SSL context with certificate
                       verification enabled using system defaults.
    
    Compliance:
        EU AI Act Article 15 - Accuracy, Robustness & Cybersecurity
        Ensures AI systems maintain cybersecurity standards through proper
        certificate verification.
    """
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = True
    ssl_context.verify_mode = ssl.CERT_REQUIRED
    return ssl_context


def create_secure_https_opener(
    ssl_context: Optional[ssl.SSLContext] = None
) -> urllib.request.OpenerDirector:
    """
    Create a secure HTTPS opener with proper SSL certificate verification.
    
    This function creates an urllib opener that enforces SSL certificate
    verification, preventing insecure connections that could compromise
    the integrity of AI system operations.
    
    Args:
        ssl_context: Optional custom SSL context. If None, uses secure defaults.
    
    Returns:
        urllib.request.OpenerDirector: An opener configured for secure HTTPS
                                       connections with certificate verification.
    
    Compliance:
        EU AI Act Article 15 - Accuracy, Robustness & Cybersecurity
        Ensures all network communications maintain security standards.
    """
    if ssl_context is None:
        ssl_context = get_secure_ssl_context()
    
    https_handler = urllib.request.HTTPSHandler(context=ssl_context)
    opener = urllib.request.build_opener(https_handler)
    return opener


def verify_ssl_enabled() -> bool:
    """
    Verify that SSL certificate verification is properly enabled.
    
    This function checks that the default SSL context has certificate
    verification enabled, ensuring compliance with security requirements.
    
    Returns:
        bool: True if SSL verification is properly enabled, False otherwise.
    
    Compliance:
        EU AI Act Article 15 - Accuracy, Robustness & Cybersecurity
        Validates that security controls are in place.
    """
    default_context = ssl.create_default_context()
    return (
        default_context.check_hostname is True and
        default_context.verify_mode == ssl.CERT_REQUIRED
    )


def disable_insecure_ssl_bypass() -> None:
    """
    Ensure that insecure SSL bypass mechanisms are not active.
    
    This function explicitly prevents the use of unverified SSL contexts
    that could bypass certificate verification. It serves as a safeguard
    against accidental or intentional disabling of security controls.
    
    REMOVED PATTERN (DO NOT USE):
        ssl._create_default_https_context = ssl._create_unverified_context
    
    This pattern was a security vulnerability that disabled certificate
    verification globally. It has been removed in favor of explicit,
    secure SSL context creation.
    
    Compliance:
        EU AI Act Article 15 - Accuracy, Robustness & Cybersecurity
        Prevents security bypass mechanisms that could compromise AI system
        integrity and robustness.
    """
    # Ensure default context uses verification
    ssl._create_default_https_context = ssl.create_default_context
