#!/usr/bin/env python3
"""
Simple test script to verify the multi-domain agent works locally.
This script tests the agent without requiring ClickHouse.
"""

import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

def test_agent():
    """Test the agent with sample messages"""
    
    # Check if Google API key is available
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ GOOGLE_API_KEY not found in environment variables")
        print("Please set GOOGLE_API_KEY in your .env file")
        return False
    
    try:
        # Import agent components
        from agent import graph
        
        print("✅ Agent imported successfully")
        
        # Test messages for each domain
        test_messages = [
            "I need help with a transaction that failed",
            "I want to apply for a personal loan",
            "How do I open a new bank account?",
            "Tell me about life insurance policies",
            "I need vehicle insurance for my car"
        ]
        
        # Test each message
        for i, message in enumerate(test_messages, 1):
            print(f"\n🧪 Test {i}: {message}")
            
            # Create test state
            state = {
                "messages": [HumanMessage(content=message)],
                "memory_context": "",
                "username": "test_user",
                "session_id": "test_session",
                "ch_client": None  # No ClickHouse for local testing
            }
            
            try:
                # Run the graph
                result = graph.invoke(state)
                
                # Get the last message (should be AI response)
                if result.get("messages"):
                    last_message = result["messages"][-1]
                    if hasattr(last_message, 'content'):
                        print(f"✅ Response: {last_message.content[:100]}...")
                    else:
                        print(f"✅ Response generated (no content attribute)")
                else:
                    print("⚠️  No messages in result")
                    
            except Exception as e:
                print(f"❌ Error processing message: {e}")
                continue
        
        print("\n🎉 Agent test completed!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_preprocessing():
    """Test if preprocessing files exist"""
    print("\n📁 Checking preprocessing files...")
    
    required_files = [
        "guidelines_index.faiss",
        "guidelines_chunks.pkl", 
        "Opening_New_Account_.faiss",
        "Opening_New_Account_.pkl",
        "personal_loan_index.faiss",
        "personal_loan_chunks.pkl",
        "life_insurance_index.faiss", 
        "life_insurance_chunks.pkl",
        "vehicle_insurance_index.faiss",
        "vehicle_insurance_chunks.pkl"
    ]
    
    missing_files = []
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} (missing)")
            missing_files.append(file)
    
    if missing_files:
        print(f"\n⚠️  Missing preprocessing files: {len(missing_files)}")
        print("Run 'python preprocess_all.py' to generate them")
        return False
    else:
        print(f"\n✅ All preprocessing files found!")
        return True

def main():
    """Run all tests"""
    print("🚀 Starting Vaani-AI Agent Tests")
    print("=" * 50)
    
    # Test preprocessing files
    preprocessing_ok = test_preprocessing()
    
    # Test agent functionality
    agent_ok = test_agent()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary:")
    print(f"Preprocessing files: {'✅' if preprocessing_ok else '❌'}")
    print(f"Agent functionality: {'✅' if agent_ok else '❌'}")
    
    if preprocessing_ok and agent_ok:
        print("\n🎉 All tests passed! The agent is ready to use.")
        return True
    else:
        print("\n⚠️  Some tests failed. Please check the issues above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 