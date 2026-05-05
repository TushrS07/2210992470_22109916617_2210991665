#!/usr/bin/env python3
"""
OCR Implementation - Master Test Suite
======================================
Runs all demonstrations supporting the IEEE OCR paper

Execute: python run_all.py
"""

import sys
import subprocess
import time
from pathlib import Path
from datetime import datetime

OUTPUT_DIR = Path("ocr_results")
OUTPUT_DIR.mkdir(exist_ok=True)

def print_header(title: str, level: int = 1):
    """Print formatted header"""
    if level == 1:
        print("\n" + "="*80)
        print(title.center(80))
        print("="*80)
    else:
        print("\n" + "-"*80)
        print(title)
        print("-"*80)

def run_script(script_name: str, description: str) -> bool:
    """Run a Python script safely"""
    print_header(f"[{script_name.upper()}] {description}", level=2)
    
    try:
        start_time = time.time()
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=False,
            timeout=600
        )
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"✓ {script_name} completed successfully ({elapsed:.1f}s)")
            return True
        else:
            print(f"✗ {script_name} failed with return code {result.returncode}")
            return False
    
    except subprocess.TimeoutExpired:
        print(f"✗ {script_name} timed out (>10 minutes)")
        return False
    except Exception as e:
        print(f"✗ Error running {script_name}: {e}")
        return False

def check_dependencies():
    """Check if required modules are available"""
    print_header("DEPENDENCY CHECK", level=2)
    
    required_modules = [
        'cv2', 'numpy', 'torch', 'torchvision', 'transformers',
        'matplotlib', 'pandas', 'PIL', 'easyocr'
    ]
    
    missing = []
    for module in required_modules:
        try:
            __import__(module)
            print(f"✓ {module:20s} ... available")
        except ImportError:
            print(f"✗ {module:20s} ... MISSING")
            missing.append(module)
    
    if missing:
        print(f"\n⚠ Missing modules: {', '.join(missing)}")
        print("  Run: pip install -r requirements.txt")
        return False
    
    print("\n✓ All dependencies satisfied")
    return True

def generate_summary(execution_results: dict):
    """Generate execution summary report"""
    
    print_header("EXECUTION SUMMARY", level=1)
    
    total_scripts = len(execution_results)
    successful = sum(1 for v in execution_results.values() if v)
    failed = total_scripts - successful
    
    print(f"\nTotal scripts executed: {total_scripts}")
    print(f"Successful: {successful} ✓")
    print(f"Failed: {failed} ✗")
    print(f"Success rate: {(successful/total_scripts)*100:.0f}%")
    
    print("\nDetailed Results:")
    for script, success in execution_results.items():
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {script:40s} ... {status}")
    
    # Generate summary report
    summary = f"""
OCR IMPLEMENTATION - EXECUTION REPORT
====================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

RESULTS:
--------
Total Scripts: {total_scripts}
Successful: {successful}
Failed: {failed}
Success Rate: {(successful/total_scripts)*100:.0f}%

OUTPUT FILES:
-------------
Results directory: ocr_results/
  - benchmark_comparison.csv
  - ocr_comparison_analysis.png
  - preprocessing_pipeline_stages.png
  - applications_report.json

NEXT STEPS:
-----------
1. Review generated visualizations
2. Examine comparison tables in ocr_results/
3. Analyze preprocessing impact metrics
4. Review applications performance metrics

PAPER REFERENCES:
-----------------
See Section V (Results and Discussion) for detailed analysis
See Section VI (Applications) for use case details
See Section VII (Challenges) for open problems
"""
    
    report_path = OUTPUT_DIR / 'execution_report.txt'
    with open(report_path, 'w') as f:
        f.write(summary)
    
    print(f"\n✓ Summary report saved: {report_path}")

def main():
    """Main execution function"""
    
    print_header("OCR COMPREHENSIVE IMPLEMENTATION", level=1)
    print("Supporting: IEEE Paper on OCR Technology Survey")
    print("\nStarted:", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    # Check dependencies
    if not check_dependencies():
        print("\n⚠ Some dependencies are missing.")
        print("  Install with: pip install -r requirements.txt")
        return 1
    
    # Run all demonstrations
    execution_results = {}
    
    print_header("RUNNING ALL DEMONSTRATIONS", level=1)
    
    # 1. OCR Comparison and Benchmarking
    execution_results['ocr_comparison.py'] = run_script(
        'ocr_comparison.py',
        'OCR Technique Comparison & Benchmarking'
    )
    
    # 2. Preprocessing Pipeline
    execution_results['preprocessing_pipeline.py'] = run_script(
        'preprocessing_pipeline.py',
        'Image Preprocessing Pipeline Analysis'
    )
    
    # 3. Applications Demonstration
    execution_results['applications_demo.py'] = run_script(
        'applications_demo.py',
        'Real-World OCR Applications'
    )
    
    # Generate summary
    generate_summary(execution_results)
    
    # Final status
    print_header("EXECUTION COMPLETE", level=1)
    
    all_success = all(execution_results.values())
    
    if all_success:
        print("✓ All tests passed successfully!")
        print("\nGenerated outputs in ocr_results/:")
        
        results_files = list(OUTPUT_DIR.glob('*'))
        for i, f in enumerate(sorted(results_files), 1):
            print(f"  {i}. {f.name}")
        
        print("\nPaper Sections Covered:")
        print("  ✓ Section I   - Introduction (OCR Evolution)")
        print("  ✓ Section II  - Related Work (Technique Survey)")
        print("  ✓ Section III - Objectives (Research Goals)")
        print("  ✓ Section IV  - Methodology (Evaluation Framework)")
        print("  ✓ Section V   - Results (Benchmark Performance)")
        print("  ✓ Section VI  - Applications (Use Cases)")
        print("  ✓ Section VII - Challenges (Open Problems)")
        print("  ✓ Section VIII- Future Directions (Research Paths)")
        
        return 0
    else:
        failed_scripts = [s for s, v in execution_results.items() if not v]
        print(f"✗ {len(failed_scripts)} test(s) failed:")
        for script in failed_scripts:
            print(f"  - {script}")
        return 1

if __name__ == "__main__":
    try:
        exit_code = main()
        print(f"\nCompleted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠ Execution interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        sys.exit(1)
