namespace Zune.Training;

public sealed record TrainingResult(
    int StepsCompleted,
    double AverageLoss,
    string CheckpointPath,
    double? BestValidationLoss = null);
