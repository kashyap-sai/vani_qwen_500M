#!/usr/bin/env python3
"""
Script to preprocess all SOP documents for the multi-domain conversational agent.
Run this script to generate embeddings and chunks for all domains.
"""

import subprocess
import sys
import os

def run_preprocessing_script(script_name):
    """Run a preprocessing script and handle errors"""
    print(f"🔄 Running {script_name}...")
    try:
        result = subprocess.run([sys.executable, script_name], 
                              capture_output=True, text=True, check=True)
        print(f"✅ {script_name} completed successfully")
        if result.stdout:
            print(f"Output: {result.stdout.strip()}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {script_name} failed with error: {e}")
        if e.stdout:
            print(f"stdout: {e.stdout}")
        if e.stderr:
            print(f"stderr: {e.stderr}")
        return False

def main():
    """Run all preprocessing scripts"""
    print("🚀 Starting preprocessing for all SOP documents...")
    
    # List of preprocessing scripts
    scripts = [
        "preprocess_guidelines.py",
        "preprocessing_bank_opening.py", 
        "preprocess_personal_loan.py",
        "preprocess_life_insurance.py",
        "preprocess_vehicle_insurance.py"
    ]
    
    # Check if scripts exist
    missing_scripts = []
    for script in scripts:
        if not os.path.exists(script):
            missing_scripts.append(script)
    
    if missing_scripts:
        print(f"❌ Missing preprocessing scripts: {missing_scripts}")
        return False
    
    # Run each preprocessing script
    success_count = 0
    for script in scripts:
        if run_preprocessing_script(script):
            success_count += 1
        else:
            print(f"⚠️  Continuing with other scripts...")
    
    print(f"\n📊 Preprocessing Summary:")
    print(f"✅ Successful: {success_count}/{len(scripts)}")
    print(f"❌ Failed: {len(scripts) - success_count}/{len(scripts)}")
    
    if success_count == len(scripts):
        print("🎉 All preprocessing completed successfully!")
        return True
    else:
        print("⚠️  Some preprocessing failed. Check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 