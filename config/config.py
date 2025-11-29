import os

# Resolving project root path (ensuring correct directory navigation) 
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Defining core data directory (structuring all project files) 
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Creating main data subdirectories (organizing workflow stages)
RAW_DIR = os.path.join(DATA_DIR, "raw")             # storing raw transcripts + metadata
PROCESSED_DIR = os.path.join(DATA_DIR, "processed") # storing cleaned + chunked transcripts
RESULTS_DIR = os.path.join(DATA_DIR, "results")     # storing chat logs + outputs
EVAL_DIR = os.path.join(DATA_DIR, "evaluation")     # storing evaluation results

# Defining reporting folders (keeping reports and figures separate) 
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")  # saving plots + charts

# Creating all necessary folders (preventing errors when writing files) ===
for d in [RAW_DIR, PROCESSED_DIR, RESULTS_DIR, EVAL_DIR, REPORTS_DIR, FIGURES_DIR]:
    os.makedirs(d, exist_ok=True)   # creating directories if missing
