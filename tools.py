# import logging
# from clickhouse_connect import get_client
# import os

# # Initialize ClickHouse client
# #ch_client = get_client(
# #    interface='http',
# #    host=os.getenv('CLICKHOUSE_HOST', 'host.docker.internal'),
# #    port=int(os.getenv('CLICKHOUSE_PORT', 8123)),
# #    username='default',
# #    password='',
# #   database='default'
# #)

# ch_client = get_client(
#     interface='http',
#     host=os.getenv('CLICKHOUSE_HOST', 'localhost'),
#     port=int(os.getenv('CLICKHOUSE_PORT', 8123)),
#     username=os.getenv('CLICKHOUSE_USER', 'default'),
#     password=os.getenv('CLICKHOUSE_PASSWORD', ''),
#     database=os.getenv('CLICKHOUSE_DB', 'default'),
#     connect_timeout=1.5,
#     send_receive_timeout=1.5,
# )

# def get_user_info_by_name(identifier: str) -> str:
#     logging.info(f"Tools.py: get_user_info_by_name called with identifier={identifier}")

#     """
#     Retrieves transaction details based on the provided transaction identifier (transaction ID, username, etc.).
    
#     Args:
#         identifier (str): The transaction identifier (could be a transaction ID, username, etc.).

#     Returns:
#         str: A formatted string with transaction details or a message indicating no transaction was found.
#     """
#     val = identifier.strip()  # Ensure no extra spaces are included
    
#     try:
#         print("Using tools for fetching the the database")
#         # Correct parameterized query with ILIKE for case-insensitive matching on all identifiers
#         query = """
#         SELECT
#             transaction_id,
#             username,
#             amount,
#             merchant_name, 
#             transaction_date,  -- Correct column name 'timestamp'
#             payment_method,
#             status,
#             failure_reason
#         FROM dummy_transaction
#         WHERE transaction_id ILIKE {val:String}  -- Case-insensitive match for transaction ID
#           OR username ILIKE {val:String}         -- Case-insensitive match for username
#           OR merchant_name ILIKE {val:String}         -- Case-insensitive match for merchant
#           OR CAST(amount AS String) ILIKE {val:String}
#           OR CAST(transaction_date AS String) ILIKE {val:String}
#           OR payment_method ILIKE {val:String}   -- Case-insensitive match for payment method
#           OR status ILIKE {val:String}           -- Case-insensitive match for status
#           OR failure_reason ILIKE {val:String}   -- Case-insensitive match for failure reason
#         """
        
       


        
#         # Execute the query with parameters correctly passed
#         result = ch_client.query(query, parameters={"val": val})
#         rows = result.result_rows
#         cols = result.column_names
        
#         if not rows:
#             logging.warning(f"No matching transaction found for ID: {val}")
#             return f"No matching transaction found for ID: {val}"
        
#         r = dict(zip(cols, rows[0]))  # Convert the result into a dictionary
        
#         # Return the formatted result
#         logging.info(f"Tools.py: get_user_info_by_name returning result: {result}")

#         return (
#             f"Transaction ID : {r['transaction_id']}\n"
#             f"Username       : {r['username']}\n"
#             f"Amount         : {r['amount']}\n"
#             f"merchant_name  : {r['merchant_name']}\n"
#             f"Date           : {r['transaction_date']}\n"
#             f"Payment Method : {r['payment_method']}\n"
#             f"Status         : {r['status']}\n"
#             f"Failure Reason : {r['failure_reason'] if r['failure_reason'] else 'N/A'}"
#         )

#     except Exception as e:
#         logging.error(f"Error querying ClickHouse: {e}")
#         return f"Error querying ClickHouse: {e}"

# tools.py
import logging
from clickhouse_connect import get_client
import os
from typing import Optional

logging.basicConfig(level=logging.INFO)

# ClickHouse client initialization (robust)
def build_ch_client():
    host = os.getenv('CLICKHOUSE_HOST', 'localhost')
    port = int(os.getenv('CLICKHOUSE_PORT', 8123))
    user = os.getenv('CLICKHOUSE_USER', 'default')
    pwd = os.getenv('CLICKHOUSE_PASSWORD', '')
    db = os.getenv('CLICKHOUSE_DB', 'default')

    try:
        client = get_client(
            interface='http',
            host=host,
            port=port,
            username=user,
            password=pwd,
            database=db,
            connect_timeout=3.0,
            send_receive_timeout=3.0,
        )
        logging.info(f"Connected to ClickHouse at {host}:{port} DB={db}")
        return client
    except Exception as e:
        logging.error(f"Failed to create ClickHouse client: {e}")
        raise

ch_client = build_ch_client()

def test_ch_connection():
    try:
        # a light query to test connectivity
        r = ch_client.query("SELECT 1")
        return True, getattr(r, "result_rows", None)
    except Exception as e:
        logging.error(f"ClickHouse connection test failed: {e}")
        return False, str(e)

def get_user_info_by_name(identifier: str) -> str:
    logging.info(f"get_user_info_by_name called with identifier={identifier}")
    val = (identifier or "").strip()
    if not val:
        return "Please provide a transaction id, username, merchant, date, or amount."

    # Use case-insensitive LIKE search pattern
    pattern = f"%{val}%"

    query = """
    SELECT
        transaction_id,
        username,
        amount,
        merchant_name,
        transaction_date,
        payment_method,
        status,
        failure_reason
    FROM dummy_transaction
    WHERE transaction_id ILIKE {val:String}
       OR username ILIKE {val:String}
       OR merchant_name ILIKE {val:String}
       OR CAST(amount AS String) ILIKE {val:String}
       OR CAST(transaction_date AS String) ILIKE {val:String}
       OR payment_method ILIKE {val:String}
       OR status ILIKE {val:String}
       OR failure_reason ILIKE {val:String}
    LIMIT 10
    """

    try:
        result = ch_client.query(query, parameters={"val": pattern})
        rows = getattr(result, "result_rows", []) or []
        cols = getattr(result, "column_names", []) or []

        if not rows:
            logging.warning(f"No matching transaction found for: {val}")
            return f"No matching transactions found for '{val}'. Please check the identifier or try a different one."

        # If multiple rows, summarize them briefly
        formatted_rows = []
        for r in rows:
            try:
                # r might be a tuple or dict depending on clickhouse_connect version
                if isinstance(r, dict):
                    rowdict = r
                else:
                    rowdict = dict(zip(cols, r))
                formatted = (
                    f"ID: {rowdict.get('transaction_id','-')} | User: {rowdict.get('username','-')} | "
                    f"Amount: {rowdict.get('amount','-')} | Merchant: {rowdict.get('merchant_name','-')} | "
                    f"Date: {rowdict.get('transaction_date','-')} | Status: {rowdict.get('status','-')}"
                )
                formatted_rows.append(formatted)
            except Exception as e:
                logging.exception(f"Error formatting row: {e}")
                continue

        if len(formatted_rows) == 1:
            # return a detailed multi-line string for single result
            r0 = rows[0]
            if isinstance(r0, dict):
                r0d = r0
            else:
                r0d = dict(zip(cols, r0))
            return (
                f"Transaction ID : {r0d.get('transaction_id','-')}\n"
                f"Username       : {r0d.get('username','-')}\n"
                f"Amount         : {r0d.get('amount','-')}\n"
                f"Merchant       : {r0d.get('merchant_name','-')}\n"
                f"Date           : {r0d.get('transaction_date','-')}\n"
                f"Payment Method : {r0d.get('payment_method','-')}\n"
                f"Status         : {r0d.get('status','-')}\n"
                f"Failure Reason : {r0d.get('failure_reason') or 'N/A'}"
            )
        else:
            # multiple results: return compact list
            header = f"Found {len(formatted_rows)} matching transactions. Showing up to 10:\n"
            return header + "\n".join(formatted_rows)

    except Exception as e:
        logging.exception(f"Error querying ClickHouse: {e}")
        return f"Error querying ClickHouse: {e}"
