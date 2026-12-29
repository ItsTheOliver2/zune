using Xunit;
using Zune.Model;
using Zune.Training;

namespace Zune.Training.Tests;

public sealed class TrainingRunnerTests
{
    [Fact]
    public void TrainsOneStepAndWritesReloadableCheckpoint()
    {
        string root = Path.Combine(Path.GetTempPath(), $"zune-training-{Guid.NewGuid():N}");
        string dataDirectory = Path.Combine(root, "data");
        string validationDirectory = Path.Combine(root, "validation");
        string checkpoint = Path.Combine(root, "models", "test-model.dat");
        Directory.CreateDirectory(dataDirectory);
        Directory.CreateDirectory(validationDirectory);

        try
        {
            File.WriteAllText(Path.Combine(dataDirectory, "tiny.txt"),
                "Zune learns one tiny training example.\nA second short line gives it more tokens.");

            File.WriteAllText(Path.Combine(validationDirectory, "held-out.txt"),
                "This validation sentence was never used for gradient updates.");

            var runner = new TrainingRunner();
            TrainingResult result = runner.Train(
                new TrainingOptions
                {
                    DatasetDirectory = dataDirectory,
                    ValidationDatasetDirectory = validationDirectory,
                    CheckpointPath = checkpoint,
                    Epochs = 1,
                    BatchSize = 1,
                    SequenceLength = 4,
                    MaximumSteps = 1,
                    LearningRate = 0.0003
                });

            Assert.Equal(1, result.StepsCompleted);
            Assert.NotNull(result.BestValidationLoss);
            Assert.True(double.IsFinite(result.BestValidationLoss.Value));
            Assert.True(File.Exists(checkpoint));
            Assert.True(File.Exists(checkpoint + ".json"));

            var loaded = ModelCheckpoint.Load(checkpoint);
            using var model = loaded.Model;
            Assert.Equal(4, loaded.Config.MaximumSequenceLength);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }
}
