#!/bin/bash
# ablation_study.sh - Systematic ablation study for agent evaluation
"""
Ablation Study: Train SwinUNETR with different agent configurations

Configurations:
1. Baseline: No agents (pure SwinUNETR)
2. Weight Agent Only: Dynamic loss weighting
3. Lesion Agent Only: Small lesion enhancement
4. All Agents: Combined system

This allows comparison of each agent's individual contribution.
"""

set -e  # Exit on error

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
DATA_DIR="/scratch/jx2011/BraTS2025-GLI-TrainingData"
BASE_OUTPUT_DIR="/scratch/jx2011/swinunetr_ablation_study"
CODE_DIR="/scratch/jx2011/swinunetr_agent_system"

# Training parameters (shared across all runs)
TASK="pre"
SPATIAL_SIZE="96 96 96"
IN_CHANNELS=4
OUT_CHANNELS=4
FEATURE_SIZE=48
DROPOUT_RATE=0.2
MAX_EPOCHS=300
VALIDATION_INTERVAL=5
BATCH_SIZE=2
LEARNING_RATE=1e-4
WEIGHT_DECAY=1e-5
GRAD_CLIP=1.0
NUM_WORKERS=0
CACHE_RATE=0.0
SEED=42

# Agent parameters
AGENT_WARMUP_EPOCHS=50
AGENT_LR=1e-3
SMALL_LESION_THRESHOLD=100
SMALL_LESION_BOOST=2.0

# SLURM parameters
PARTITION="gpu"
TIME_LIMIT="48:00:00"
MEM="64GB"
CPUS_PER_TASK=8
GPUS=1

# ============================================================================
# EXPERIMENT CONFIGURATIONS
# ============================================================================

declare -A EXPERIMENTS
EXPERIMENTS=(
    ["baseline"]="none"
    ["weight_agent"]="weight"
    ["lesion_agent"]="lesion"
    ["all_agents"]="all"
)

declare -A DESCRIPTIONS
DESCRIPTIONS=(
    ["baseline"]="Pure SwinUNETR (no agents)"
    ["weight_agent"]="SwinUNETR + Weight Adjustment Agent"
    ["lesion_agent"]="SwinUNETR + Small Lesion Agent"
    ["all_agents"]="SwinUNETR + All Agents"
)

# ============================================================================
# FUNCTIONS
# ============================================================================

create_experiment_dir() {
    local exp_name=$1
    local exp_dir="${BASE_OUTPUT_DIR}/${exp_name}"
    mkdir -p "${exp_dir}"
    echo "${exp_dir}"
}

create_slurm_script() {
    local exp_name=$1
    local agent_mode=$2
    local output_dir=$3
    local script_path="${output_dir}/run_${exp_name}.sh"
    
    cat > "${script_path}" << SLURMEOF
#!/bin/bash
#SBATCH --job-name=ablation_${exp_name}
#SBATCH --partition=${PARTITION}
#SBATCH --time=${TIME_LIMIT}
#SBATCH --mem=${MEM}
#SBATCH --cpus-per-task=${CPUS_PER_TASK}
#SBATCH --gres=gpu:${GPUS}
#SBATCH --output=${output_dir}/slurm_%j.out
#SBATCH --error=${output_dir}/slurm_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=\${USER}@nyu.edu

echo "=========================================="
echo "ABLATION STUDY: ${exp_name}"
echo "=========================================="
echo "Description: ${DESCRIPTIONS[$exp_name]}"
echo "Agent Mode: ${agent_mode}"
echo "Output Dir: ${output_dir}"
echo "Started: \$(date)"
echo "=========================================="

# Load modules
module purge
module load anaconda3/2020.07
module load cudnn/11.3.1

# Activate environment
source activate /scratch/\${USER}/conda_envs/swinunetr

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Navigate to code directory
cd ${CODE_DIR}

# Run training
python train_swinunetr.py \\
    --data_dir ${DATA_DIR} \\
    --output_dir ${output_dir} \\
    --task ${TASK} \\
    --spatial_size ${SPATIAL_SIZE} \\
    --in_channels ${IN_CHANNELS} \\
    --out_channels ${OUT_CHANNELS} \\
    --feature_size ${FEATURE_SIZE} \\
    --dropout_rate ${DROPOUT_RATE} \\
    --max_epochs ${MAX_EPOCHS} \\
    --validation_interval ${VALIDATION_INTERVAL} \\
    --batch_size ${BATCH_SIZE} \\
    --learning_rate ${LEARNING_RATE} \\
    --weight_decay ${WEIGHT_DECAY} \\
    --grad_clip ${GRAD_CLIP} \\
    --agent_mode ${agent_mode} \\
    --agent_warmup_epochs ${AGENT_WARMUP_EPOCHS} \\
    --agent_lr ${AGENT_LR} \\
    --small_lesion_threshold ${SMALL_LESION_THRESHOLD} \\
    --small_lesion_boost ${SMALL_LESION_BOOST} \\
    --num_workers ${NUM_WORKERS} \\
    --cache_rate ${CACHE_RATE} \\
    --save_interval 50 \\
    --use_brats_metrics \\
    --device cuda \\
    --seed ${SEED}

EXIT_CODE=\$?

echo "=========================================="
echo "Finished: \$(date)"
echo "Exit Code: \${EXIT_CODE}"
echo "=========================================="

# Save completion marker
if [ \${EXIT_CODE} -eq 0 ]; then
    touch ${output_dir}/COMPLETED
    echo "SUCCESS" > ${output_dir}/status.txt
else
    echo "FAILED" > ${output_dir}/status.txt
fi

exit \${EXIT_CODE}
SLURMEOF
    
    chmod +x "${script_path}"
    echo "${script_path}"
}

submit_experiment() {
    local exp_name=$1
    local agent_mode=$2
    
    echo ""
    echo "Setting up experiment: ${exp_name}"
    echo "  Agent mode: ${agent_mode}"
    echo "  Description: ${DESCRIPTIONS[$exp_name]}"
    
    # Create experiment directory
    local exp_dir=$(create_experiment_dir "${exp_name}")
    
    # Create SLURM script
    local script_path=$(create_slurm_script "${exp_name}" "${agent_mode}" "${exp_dir}")
    
    # Submit job
    local job_id=$(sbatch "${script_path}" | awk '{print $NF}')
    
    echo "  Output directory: ${exp_dir}"
    echo "  SLURM script: ${script_path}"
    echo "  Job ID: ${job_id}"
    
    # Save job info
    echo "${job_id}" > "${exp_dir}/job_id.txt"
    echo "Submitted at: $(date)" >> "${exp_dir}/job_info.txt"
    echo "Agent mode: ${agent_mode}" >> "${exp_dir}/job_info.txt"
    
    return 0
}

# ============================================================================
# MAIN EXECUTION
# ============================================================================

main() {
    echo "=========================================="
    echo "SWINUNETR ABLATION STUDY"
    echo "=========================================="
    echo "Base output directory: ${BASE_OUTPUT_DIR}"
    echo "Number of experiments: ${#EXPERIMENTS[@]}"
    echo "=========================================="
    
    # Create base directory
    mkdir -p "${BASE_OUTPUT_DIR}"
    
    # Save study configuration
    cat > "${BASE_OUTPUT_DIR}/study_config.txt" << CONFIG
Ablation Study Configuration
========================================
Date: $(date)
User: ${USER}
Host: $(hostname)

Data Directory: ${DATA_DIR}
Task: ${TASK}
Max Epochs: ${MAX_EPOCHS}
Validation Interval: ${VALIDATION_INTERVAL}
Batch Size: ${BATCH_SIZE}
Learning Rate: ${LEARNING_RATE}
Seed: ${SEED}

Experiments:
$(for exp in "${!EXPERIMENTS[@]}"; do
    echo "  ${exp}: ${EXPERIMENTS[$exp]} - ${DESCRIPTIONS[$exp]}"
done)
========================================
CONFIG
    
    echo ""
    echo "Study configuration saved to: ${BASE_OUTPUT_DIR}/study_config.txt"
    
    # Submit each experiment
    echo ""
    echo "Submitting experiments..."
    
    local job_ids=()
    
    for exp_name in baseline weight_agent lesion_agent all_agents; do
        agent_mode="${EXPERIMENTS[$exp_name]}"
        submit_experiment "${exp_name}" "${agent_mode}"
        sleep 2  # Brief pause between submissions
    done
    
    echo ""
    echo "=========================================="
    echo "All experiments submitted!"
    echo "=========================================="
    echo ""
    echo "Monitor progress:"
    echo "  squeue -u ${USER}"
    echo ""
    echo "Check outputs:"
    echo "  ls -lh ${BASE_OUTPUT_DIR}/*/slurm_*.out"
    echo ""
    echo "View results:"
    echo "  bash compare_results.sh"
}

# ============================================================================
# INTERACTIVE MODE
# ============================================================================

if [ "${1}" == "--interactive" ] || [ "${1}" == "-i" ]; then
    echo "=========================================="
    echo "INTERACTIVE MODE"
    echo "=========================================="
    echo ""
    echo "Available experiments:"
    echo "  1. baseline - Pure SwinUNETR"
    echo "  2. weight_agent - Weight Adjustment Agent"
    echo "  3. lesion_agent - Small Lesion Agent"
    echo "  4. all_agents - All Agents"
    echo "  5. all - Run all experiments"
    echo ""
    read -p "Select experiment (1-5): " choice
    
    case ${choice} in
        1) submit_experiment "baseline" "none" ;;
        2) submit_experiment "weight_agent" "weight" ;;
        3) submit_experiment "lesion_agent" "lesion" ;;
        4) submit_experiment "all_agents" "all" ;;
        5) main ;;
        *) echo "Invalid choice"; exit 1 ;;
    esac
    
elif [ "${1}" == "--help" ] || [ "${1}" == "-h" ]; then
    echo "Usage: bash ablation_study.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  (no args)        Run all experiments"
    echo "  -i, --interactive  Interactive mode"
    echo "  -h, --help      Show this help"
    echo ""
    echo "Experiments:"
    for exp in "${!DESCRIPTIONS[@]}"; do
        echo "  ${exp}: ${DESCRIPTIONS[$exp]}"
    done
    
else
    # Run all experiments
    main
fi




