#!/bin/bash
# monitor_training.sh - Monitor ongoing SwinUNETR training

# Check if job ID is provided
if [ $# -eq 0 ]; then
    echo "Usage: ./monitor_training.sh <job_id>"
    echo ""
    echo "Or use ./monitor_training.sh latest to monitor the most recent job"
    echo ""
    echo "Your current jobs:"
    squeue -u $USER
    exit 1
fi

JOB_ID=$1

# If "latest" is specified, get the most recent job
if [ "$JOB_ID" == "latest" ]; then
    JOB_ID=$(squeue -u $USER --format="%i" --sort=-S | head -2 | tail -1)
    if [ -z "$JOB_ID" ]; then
        echo "No running jobs found"
        exit 1
    fi
    echo "Monitoring latest job: $JOB_ID"
fi

# Get job info
echo "=========================================="
echo "Training Monitor - Job $JOB_ID"
echo "=========================================="
echo ""

# Check job status
squeue -j $JOB_ID 2>/dev/null
if [ $? -ne 0 ]; then
    echo "Job $JOB_ID not found in queue"
    echo "The job may have completed or failed."
    echo ""
    echo "Checking for output files..."
fi

echo ""
echo "----------------------------------------"
echo "Recent Training Progress:"
echo "----------------------------------------"

# Find the output file
OUTPUT_FILE="/scratch/$USER/logs/swin_h5_300ep_${JOB_ID}.out"

if [ -f "$OUTPUT_FILE" ]; then
    # Extract epoch information
    echo "Last 5 epochs:"
    grep -E "Epoch [0-9]+/300" "$OUTPUT_FILE" | tail -5
    
    echo ""
    echo "Last validation results:"
    grep -E "Mean Dice Score:|Val Loss:" "$OUTPUT_FILE" | tail -4
    
    echo ""
    echo "Best model updates:"
    grep "New best model" "$OUTPUT_FILE" | tail -3
    
    echo ""
    echo "Current status:"
    tail -1 "$OUTPUT_FILE"
    
    # Check for errors
    ERROR_FILE="/scratch/$USER/logs/swin_h5_300ep_${JOB_ID}.err"
    if [ -f "$ERROR_FILE" ] && [ -s "$ERROR_FILE" ]; then
        echo ""
        echo "----------------------------------------"
        echo "WARNING: Errors detected:"
        echo "----------------------------------------"
        tail -5 "$ERROR_FILE"
    fi
    
    # Estimate time remaining
    echo ""
    echo "----------------------------------------"
    echo "Time Estimation:"
    echo "----------------------------------------"
    
    # Count completed epochs
    COMPLETED_EPOCHS=$(grep -c "^Epoch [0-9]*/300$" "$OUTPUT_FILE" 2>/dev/null || echo "0")
    echo "Completed epochs: $COMPLETED_EPOCHS / 300"
    
    if [ "$COMPLETED_EPOCHS" -gt 0 ]; then
        # Get job start time
        START_TIME=$(sacct -j $JOB_ID --format=Start --noheader | head -1 | xargs)
        CURRENT_TIME=$(date +%s)
        START_SECONDS=$(date -d "$START_TIME" +%s 2>/dev/null || echo "0")
        
        if [ "$START_SECONDS" -gt 0 ]; then
            ELAPSED=$((CURRENT_TIME - START_SECONDS))
            TIME_PER_EPOCH=$((ELAPSED / COMPLETED_EPOCHS))
            REMAINING_EPOCHS=$((300 - COMPLETED_EPOCHS))
            REMAINING_TIME=$((TIME_PER_EPOCH * REMAINING_EPOCHS))
            
            echo "Time per epoch: ~$((TIME_PER_EPOCH / 60)) minutes"
            echo "Estimated remaining: ~$((REMAINING_TIME / 3600)) hours"
            ESTIMATED_COMPLETION=$(date -d "+${REMAINING_TIME} seconds")
            echo "Estimated completion: $ESTIMATED_COMPLETION"
        fi
    fi
    
else
    echo "Output file not found: $OUTPUT_FILE"
    echo "The job may not have started yet or may be using a different name."
fi

echo ""
echo "=========================================="
echo "For continuous monitoring, use:"
echo "  tail -f $OUTPUT_FILE"
echo ""
echo "To check GPU usage:"
echo "  ssh \$(squeue -j $JOB_ID -o %N -h) nvidia-smi"
echo "=========================================="