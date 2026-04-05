"""
Environment utilities for production/development mode handling
"""

import os
from dotenv import load_dotenv

load_dotenv()

def is_production_mode():
    """Check if running in production mode"""
    node_env = os.getenv('NODE_ENV', 'development').lower()
    return node_env == 'production'

def is_debug_mode():
    """Check if running in debug/development mode via NODE_ENV"""
    return not is_production_mode()

def is_explicit_debug_mode():
    """Check if the DEBUG variable is explicitly set to true in the .env file"""
    return os.getenv('DEBUG', 'false').lower() in ('true', '1', 't', 'y', 'yes')

def get_log_level():
    """Get appropriate log level based on environment"""
    return "ERROR" if is_production_mode() else "INFO"

def get_max_rows():
    """Get the maximum number of search result rows to fetch from Supabase (default: 5)"""
    try:
        return int(os.getenv('MAX_ROWS', '5'))
    except (ValueError, TypeError):
        return 5

def get_max_links_per_row():
    """Get the maximum number of unique links from EACH search result row (default: 3)"""
    try:
        return int(os.getenv('MAX_LINKS_PER_ROW', '3'))
    except (ValueError, TypeError):
        return 3

def should_save_intermediate_files():
    """Check if intermediate files should be saved"""
    return is_debug_mode()

def should_save_stage_outputs(stage_name):
    """Check if stage outputs should be saved"""
    if is_production_mode():
        # In production, only save Stage 3 final output
        return stage_name == 'stage_3'
    return True  # In debug mode, save all stages
