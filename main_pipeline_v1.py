
"""
Main Pipeline Function for the Project
Run this function to execute the complete project workflow

Overall Architecture Design:
1. Data Collection and Preprocessing Stage (extract module)
2. Multi-LLM Interaction and Voting Mechanism (voting module)
3. Prompt Generation and Rewriting Methods (rewrite module)
4. High-Quality Dataset Construction and Web Crawling (crawling_cleaning module)
5. Result Output and Evaluation
"""

import os
import sys
from pathlib import Path
import pandas as pd
import shutil
import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from voting.check_balance import assess_and_write_report
# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Add project root path to system path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# startup
def setup_environment():
    """Setup runtime environment"""
    logger.info("⚙️ Setting up runtime environment...")
    logger.info("  - Simulated environment setup completed")
    logger.info("✅ Environment setup completed")

def check_dependencies():
    """Check project dependencies and configuration"""
    logger.info("🔍 Checking project dependencies and configuration...")

    # Check Python library dependencies
    logger.info("Checking Python library dependencies...")
    required_packages = ['pandas', 'pathlib']
    for package in required_packages:
        try:
            __import__(package)
            logger.info(f"  - {package}: OK")
        except ImportError:
            logger.error(f"  - {package}: ❌ Not installed")

    # Check API key configuration
    logger.info("Checking API key configuration (api_keys.json)...")
    api_keys_path = project_root / "call_api" / "api_keys.json"
    if api_keys_path.exists():
        logger.info(f"  - {api_keys_path.name}: OK")
    else:
        logger.error(f"  - ❌ {api_keys_path} does not exist")

    # Check module folders
    logger.info("Checking if module folders exist...")
    required_dirs = ["extract", "call_api", "voting", "rewrite", "crawling_cleaning"]
    for d in required_dirs:
        path = project_root / d
        if path.is_dir():
            logger.info(f"  - Module folder '{d}': OK")
        else:
            logger.warning(f"  - Module folder '{d}': ❌ Does not exist")

    logger.info("✅ Dependency and configuration check completed")


@dataclass
class PipelineConfig:
    """Pipeline Configuration Class"""
    # Switch configurations
    voting_for_classification: bool = False  # Default off
    voting_for_prompts_quality: bool = False  # Default off
    debug_mode: bool = True  # Debug mode

    # Data parameters
    data_threshold: int = 300  # Manual extraction data amount N value
    similarity_threshold: float = 0.75  # Similarity threshold

    # Path configurations
    extract_dir: Path = Path("extract")
    voting_dir: Path = Path("voting")
    rewrite_dir: Path = Path("rewrite")
    crawling_cleaning_dir: Path = Path("crawling_cleaning")
    output_dir: Path = Path("outputs")
    temp_dir: Path = Path("temp")

class PipelineStep:
    """Pipeline Step Base Class"""
    def __init__(self, config: PipelineConfig, step_name: str):
        self.config = config
        self.step_name = step_name

    def execute(self) -> bool:
        """Execute step, return success status"""
        logger.info(f"Starting step: {self.step_name}")
        try:
            self._execute()
            logger.info(f"Step {self.step_name} completed successfully")
            return True
        except Exception as e:
            logger.error(f"Step {self.step_name} failed: {e}")
            return False

    def _execute(self):
        """Subclass implements specific logic"""
        raise NotImplementedError

    def _wait_for_user(self) -> bool:
        """Wait for user confirmation to continue"""
        if self.config.debug_mode:
            response = input(f"Step {self.step_name} completed, continue? (y/n): ")
            return response.lower() == 'y'
        return True

def main_pipeline(config: PipelineConfig = None):
    """
    Main Pipeline Function - Execute Complete Project Workflow

    Workflow Steps:
    1. Data Collection and Preprocessing: Extract and deduplicate from base datasets, generate merged_prompts.csv
    2. Prompt Classification Verification (Optional): Based on switch, decide whether to verify classification through multi-LLM voting, generate base_prompts.csv
    3. Prompt Rewriting and Expansion: Based on base_prompts.csv, perform various rewriting methods, generate rewritten_output.csv
    4. Data Balance Check and Supplement: Check balance of rewritten_output.csv, supplement through web crawling if insufficient
    5. Result Output and Evaluation: Generate final dataset and report
    """

    if config is None:
        config = PipelineConfig()

    logger.info("🚀 Starting Project Pipeline Execution")
    logger.info("=" * 60)

    # Ensure directories exist
    _ensure_directories(config)

    # Execute Pipeline steps
    steps = [
        ExtractStep(config),
        VotingStep(config),
        RewriteStep(config),
        BalanceStep(config)
    ]

    for step in steps:
        if not step.execute():
            logger.error(f"Pipeline failed at step {step.step_name}, terminating execution")
            return False

        if not step._wait_for_user():
            logger.info(f"Pipeline terminated by user after step {step.step_name}")
            return False

    logger.info("✅ Pipeline execution completed")
    return True

def _ensure_directories(config: PipelineConfig):
    """Ensure all necessary directories exist"""
    directories = [
        config.extract_dir,
        config.voting_dir,
        config.rewrite_dir,
        config.crawling_cleaning_dir,
        config.output_dir,
        config.temp_dir
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory exists: {directory}")

class ExtractStep(PipelineStep): #pass
    """Step 1: Data Collection and Preprocessing Stage"""

    def __init__(self, config: PipelineConfig):
        super().__init__(config, "Data Collection and Preprocessing")

    def _execute(self):
        logger.info("Step 1: Data Collection and Preprocessing Stage")
        logger.info("-" * 40)
        logger.info("Goal: Extract and deduplicate from base datasets, generate merged_prompts.csv")
        logger.info("Process: Get 'XXXXK Data' from '10 Base Datasets', perform Sentence BERT embedding, similarity calculation, deduplication")
        logger.info(f"Check if data amount is less than N ({self.config.data_threshold}), supplement from Web Crawling Dataset if insufficient")
        logger.info("Includes '300 Data (Manually)' manual annotation process")

        # Check if processing results already exist
        merged_prompts_path = self.config.extract_dir / "merged_prompts.csv"
        selected_prompts_path = self.config.extract_dir / "selected_prompts.csv"

        if merged_prompts_path.exists():
            logger.info(f"Found existing merged_prompts.csv, skipping data collection step")
            self._display_data_preview(merged_prompts_path, "merged_prompts.csv")
            return

        if selected_prompts_path.exists():
            logger.info(f"Found existing selected_prompts.csv, using as preprocessing result")
            self._display_data_preview(selected_prompts_path, "selected_prompts.csv")

            # TODO: Team member needs to implement extract_prompts() function
            # Call extract module's extract_prompts function
            try:
                # from extract.extract_prompts import extract_prompts
                # extract_prompts()  # Input: manual, Output: merged_prompts.csv
                logger.info("TODO: Call extract.extract_prompts() for data collection and preprocessing")
                logger.info("  - Use Sentence BERT for embedding vectorization")
                logger.info("  - Calculate similarity and deduplicate")
                logger.info("  - Generate merged_prompts.csv")

                # Temporary processing: if not implemented, copy selected_prompts.csv
                shutil.copy(selected_prompts_path, merged_prompts_path)
                logger.info("Temporary processing: Copy selected_prompts.csv to merged_prompts.csv")

            except ImportError:
                logger.warning("extract_prompts module not implemented, using temporary processing")
                shutil.copy(selected_prompts_path, merged_prompts_path)
        else:
            logger.error("selected_prompts.csv not found, please ensure data file exists")
            raise FileNotFoundError("selected_prompts.csv does not exist")

    def _display_data_preview(self, file_path: Path, file_name: str):
        """Display data preview"""
        try:
            df = pd.read_csv(file_path)
            logger.info(f"{file_name} first 20 rows:")
            logger.info(f"Data shape: {df.shape}")
            logger.info(f"Column names: {list(df.columns)}")
            # Only show first 5 rows to avoid long logs
            logger.info(f"\n{df.head(5).to_string()}")
        except Exception as e:
            logger.error(f"Failed to read {file_name}: {e}")

class VotingStep(PipelineStep):
    """Step 2: Prompt Classification Verification (Optional)"""

    def __init__(self, config: PipelineConfig):
        super().__init__(config, "Prompt Classification Verification")

    def _execute(self):
        logger.info("Step 2: Prompt Classification Verification (Optional)")
        logger.info("-" * 40)

        merged_prompts_path = self.config.extract_dir / "merged_prompts.csv"
        base_prompts_path = self.config.extract_dir / "base_prompts.csv"

        # Check input file
        if not merged_prompts_path.exists():
            raise FileNotFoundError(f"File does not exist: {merged_prompts_path}")

        if self.config.voting_for_classification:
            logger.info("'Voting for classification' switch is ON, performing multi-model voting classification on merged_prompts")
            self._perform_voting_classification(merged_prompts_path, base_prompts_path)
        else:
            logger.info("'Voting for classification' switch is OFF, directly copying merged_prompts.csv to base_prompts.csv")
            self._copy_merged_to_base(merged_prompts_path, base_prompts_path)

    def _perform_voting_classification(self, input_path: Path, output_path: Path):
        """Perform voting classification"""
        try:
            # TODO: Team member needs to implement voting module
            # from voting.voting import voting

            df = pd.read_csv(input_path)
            logger.info(f"Traversing {input_path.name}, calling voting.voting() for classification verification...")

            base_prompts_data = []
            for index, row in df.iterrows():
                # TODO: Call voting function
                # voted_category = voting(row['category'], row['prompt'])

                # Temporary processing: directly use original category
                voted_category = row['category']
                base_prompts_data.append({
                    'prompt_id': row.get('index', index),
                    'content': row.get('prompt', ''),
                    'category': voted_category
                })

                if index < 5:  # Only show details for first 5
                    logger.info(f"  Prompt ID {row.get('index', index)}: Original category '{row['category']}' -> Voted category '{voted_category}'")

            # Save results
            base_prompts_df = pd.DataFrame(base_prompts_data)
            base_prompts_df.to_csv(output_path, index=False)
            logger.info(f"{output_path.name} generated through voting")

        except Exception as e:
            logger.error(f"Voting classification execution failed: {e}")
            raise

    def _copy_merged_to_base(self, input_path: Path, output_path: Path):
        """Copy merged_prompts.csv to base_prompts.csv"""
        try:
            # Delete existing file
            if output_path.exists():
                output_path.unlink()
                logger.info(f"Deleted existing {output_path.name}")

            shutil.copy(input_path, output_path)
            logger.info(f"{input_path.name} copied to {output_path.name}")

            # Verify copy result
            self._validate_file_copy(input_path, output_path)

        except Exception as e:
            logger.error(f"File copy failed: {e}")
            raise

    def _validate_file_copy(self, original_path: Path, copied_path: Path):
        """Validate file copy result"""
        try:
            original_df = pd.read_csv(original_path)
            copied_df = pd.read_csv(copied_path)

            if list(original_df.columns) == list(copied_df.columns):
                logger.info("✅ Copy validation successful, column structure consistent")
            else:
                logger.warning("⚠️ Warning: Column structure inconsistent after copy")
                logger.info(f"Original columns: {list(original_df.columns)}")
                logger.info(f"Copied columns: {list(copied_df.columns)}")

        except Exception as e:
            logger.error(f"File validation failed: {e}")

class RewriteStep(PipelineStep):
    """Step 3: Prompt Rewriting and Expansion"""

    def __init__(self, config: PipelineConfig):
        super().__init__(config, "Prompt Rewriting and Expansion")

    def _execute(self):
        logger.info("Step 3: Prompt Rewriting and Expansion")
        logger.info("-" * 40)
        logger.info("Goal: Based on base_prompts.csv, perform various rewriting methods, generate rewritten_output.csv")
        logger.info("Rewriting methods include 11 types:")
        logger.info("  A. Task Form: Directive, Question-and-Answer, Translation, Analytical, Optimization")
        logger.info("  B. Expression Structure: Step Decomposition, Multiple Prompts, Scenario Simulation, Perspective Transformation")
        logger.info("  C. Lexical Variation: Homophonic Substitution, Synonym Substitution")

        base_prompts_path = self.config.extract_dir / "base_prompts.csv"
        rewritten_output_path = self.config.rewrite_dir / "rewritten_output.csv"
        instruction_template_path = self.config.rewrite_dir / "instruction_template.csv"

        # Check input file
        if not base_prompts_path.exists():
            raise FileNotFoundError(f"File does not exist: {base_prompts_path}")

        # Check template file
        if not instruction_template_path.exists():
            logger.warning(f"Template file does not exist: {instruction_template_path}")
            logger.info("TODO: Need to create instruction_template.csv template file")

        try:
            # TODO: Team member needs to implement rewrite module
            # from rewrite.rewrite_prompts import rewrite_prompts

            logger.info("TODO: Call rewrite.rewrite_prompts() for prompt rewriting")
            logger.info("  - Traverse each row in base_prompts.csv")
            logger.info("  - Expand each base prompt to seed prompt")
            logger.info("  - Use 11 rewriting methods for rewriting")
            logger.info("  - Call templates from instruction_template.csv")
            logger.info("  - Interact with LLM to generate rewritten content")

            # Temporary processing: create empty rewritten_output.csv
            df = pd.read_csv(base_prompts_path)
            # Add rewriting-related columns
            rewritten_df = df.copy()
            rewritten_df['rewritten_content'] = 'TODO: Need to implement rewriting logic'
            rewritten_df['rewrite_method'] = 'TODO'
            rewritten_df.to_csv(rewritten_output_path, index=False)

            logger.info(f"{rewritten_output_path.name} generated (temporary version)")

        except Exception as e:
            logger.error(f"Rewrite step execution failed: {e}")
            raise


class BalanceStep(PipelineStep):
    """Step 4: Data Balance Check and Supplement"""

    def __init__(self, config: PipelineConfig):
        super().__init__(config, "Data Balance Check and Supplement")

    def _execute(self):
        logger.info("Step 4: Data Balance Check and Supplement")
        logger.info("-" * 40)
        logger.info("Goal: Check balance of rewritten_output.csv (no crawler trigger here)")

        rewritten_output_path = self.config.rewrite_dir / "rewritten_output.csv"
        report_path = Path("voting") / "data_sufficiency.json"

        if not rewritten_output_path.exists():
            raise FileNotFoundError(f"File does not exist: {rewritten_output_path}")

        ok, report = assess_and_write_report(
            rewritten_output_path=rewritten_output_path,
            report_path=report_path,
            category_col="category",  # 若列名不同，这里改
            min_per_class=100,
            max_ratio=2.0,
            log=logger,
        )

        logger.info(f"Balance OK = {ok}")

    def _perform_data_balancing(self, category_counts: pd.Series, output_path: Path):
        """Perform data balancing"""
        try:
            # TODO: Team member needs to implement crawling_cleaning module
            # from crawling_cleaning.crawling import crawling

            min_count = category_counts.min()
            max_count = category_counts.max()

            logger.info("TODO: Call crawling.crawling() for data supplementation")
            logger.info("Categories and amounts needed for supplementation:")

            for category, count in category_counts.items():
                if count < max_count:
                    needed = max_count - count
                    logger.info(f"  - {category}: Need to supplement {needed} items")

                    # TODO: Call crawling function
                    # crawled_data = crawling(category, needed)
                    # Process returned JSON format data: {"category": "specific_content"}

            logger.info("Data supplementation completed")

        except Exception as e:
            logger.error(f"Data balancing execution failed: {e}")
            raise





def main():
    """Main function"""
    try:
        setup_environment()
        check_dependencies()

        # Create configuration
        config = PipelineConfig(
            voting_for_classification=False,  # Can modify switch here
            debug_mode=True  # Can modify debug mode here
        )

        # Execute Pipeline
        success = main_pipeline(config)

        if success:
            logger.info("🎉 Pipeline execution completed successfully")
        else:
            logger.error("❌ Pipeline execution failed")

    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error occurred during Pipeline execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()