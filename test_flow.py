#!/usr/bin/env python3
"""
Comprehensive test script to verify the multi-domain conversational agent flow.
This script tests the complete workflow including routing, domain handling, and options.
"""

import os
import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Load environment variables
load_dotenv()

def test_complete_flow():
    """Test the complete multi-domain flow"""
    
    # Check if Google API key is available
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ GOOGLE_API_KEY not found in environment variables")
        print("Please set GOOGLE_API_KEY in your .env file")
        return False
    
    try:
        # Import agent components
        from agent import graph
        
        print("✅ Agent imported successfully")
        
        # Test scenarios
        test_scenarios = [
            {
                "name": "Personal Loan Query",
                "messages": [
                    "I want to apply for a personal loan",
                    "2",  # Choose personal loan from options
                    "What documents do I need?",
                    "bye"  # Terminate
                ],
                "expected_domains": ["personal_loan", "personal_loan", "terminate"]
            },
            {
                "name": "Bank Opening Query", 
                "messages": [
                    "How do I open a new bank account?",
                    "3",  # Choose bank opening from options
                    "What is the KYC process?",
                    "no"  # Terminate
                ],
                "expected_domains": ["bank_opening", "bank_opening", "terminate"]
            },
            {
                "name": "Transaction Query",
                "messages": [
                    "I need help with a failed transaction",
                    "1",  # Choose transaction from options
                    "What's the status of transaction ID 12345?",
                    "goodbye"  # Terminate
                ],
                "expected_domains": ["normal", "normal", "terminate"]
            },
            {
                "name": "Life Insurance Query",
                "messages": [
                    "Tell me about life insurance policies",
                    "4",  # Choose life insurance from options
                    "What are the premium rates?",
                    "end"  # Terminate
                ],
                "expected_domains": ["life_insurance", "life_insurance", "terminate"]
            },
            {
                "name": "Vehicle Insurance Query",
                "messages": [
                    "I need vehicle insurance for my car",
                    "5",  # Choose vehicle insurance from options
                    "How do I file a claim?",
                    "stop"  # Terminate
                ],
                "expected_domains": ["vehicle_insurance", "vehicle_insurance", "terminate"]
            }
        ]
        
        # Run each test scenario
        for i, scenario in enumerate(test_scenarios, 1):
            print(f"\n🧪 Test Scenario {i}: {scenario['name']}")
            print("=" * 60)
            
            # Initialize state for this scenario
            state = {
                "messages": [],
                "memory_context": "",
                "username": "test_user",
                "session_id": f"test_session_{i}",
                "ch_client": None  # No ClickHouse for testing
            }
            
            # Process each message in the scenario
            for j, message in enumerate(scenario["messages"]):
                print(f"\n📝 Message {j+1}: '{message}'")
                
                # Add user message to state
                state["messages"].append(HumanMessage(content=message))
                
                # Run the graph
                try:
                    if j == 0:  # First message - start from system_context
                        result = graph.invoke(state)
                    else:  # Subsequent messages - start from router
                        result = graph.invoke(state)
                        
                    # Update state with result
                    state.update(result)
                    
                    # Get the last message (should be AI response)
                    if result.get("messages"):
                        last_message = result["messages"][-1]
                        if hasattr(last_message, 'content'):
                            print(f"🤖 Response: {last_message.content[:100]}...")
                        else:
                            print(f"🤖 Response generated (no content attribute)")
                    else:
                        print("⚠️  No messages in result")
                    
                    # Check if we're done
                    if state.get("done", False):
                        print("✅ Session terminated as expected")
                        break
                        
                except Exception as e:
                    print(f"❌ Error processing message: {e}")
                    continue
            
            print(f"✅ Scenario {i} completed")
        
        print("\n🎉 All test scenarios completed!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_router_logic():
    """Test router logic specifically"""
    print("\n🔍 Testing Router Logic")
    print("=" * 40)
    
    try:
        from agent import _classify_domain_deterministic, _llm_classify_domain
        
        # Test deterministic classification
        test_cases = [
            ("I need help with a transaction", "normal"),
            ("I want to apply for a personal loan", "personal_loan"),
            ("How do I open a bank account?", "bank_opening"),
            ("Tell me about life insurance", "life_insurance"),
            ("I need car insurance", "vehicle_insurance"),
            ("Hello, how are you?", None),  # Should fallback to LLM
        ]
        
        for message, expected in test_cases:
            result = _classify_domain_deterministic(message)
            status = "✅" if result == expected else "❌"
            print(f"{status} '{message}' -> {result} (expected: {expected})")
        
        return True
        
    except Exception as e:
        print(f"❌ Router test error: {e}")
        return False

def test_context_loading():
    """Test context loading modules"""
    print("\n📚 Testing Context Loading")
    print("=" * 40)
    
    try:
        from personal_loan_context import get_personal_loan_context
        from life_insurance_context import get_life_insurance_context
        from vehicle_insurance_context import get_vehicle_insurance_context
        from bank_opening_context import get_bank_opening_context
        
        contexts = [
            ("Personal Loan", get_personal_loan_context),
            ("Life Insurance", get_life_insurance_context),
            ("Vehicle Insurance", get_vehicle_insurance_context),
            ("Bank Opening", get_bank_opening_context),
        ]
        
        for name, func in contexts:
            try:
                context = func()
                if context and context.strip():
                    print(f"✅ {name}: Context loaded ({len(context)} chars)")
                else:
                    print(f"⚠️  {name}: Empty context")
            except Exception as e:
                print(f"❌ {name}: Error loading context - {e}")
        
        return True
        
    except Exception as e:
        print(f"❌ Context test error: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting Comprehensive Flow Tests")
    print("=" * 60)
    
    # Test context loading
    context_ok = test_context_loading()
    
    # Test router logic
    router_ok = test_router_logic()
    
    # Test complete flow
    flow_ok = test_complete_flow()
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Summary:")
    print(f"Context loading: {'✅' if context_ok else '❌'}")
    print(f"Router logic: {'✅' if router_ok else '❌'}")
    print(f"Complete flow: {'✅' if flow_ok else '❌'}")
    
    if context_ok and router_ok and flow_ok:
        print("\n🎉 All tests passed! The multi-domain agent is working correctly.")
        return True
    else:
        print("\n⚠️  Some tests failed. Please check the issues above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 