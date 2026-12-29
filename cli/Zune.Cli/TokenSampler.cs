namespace Zune.Cli;

/// <summary>Chooses a token from model logits using greedy or temperature/top-k sampling.</summary>
public static class TokenSampler
{
    public static int Sample(
        IReadOnlyList<float> logits,
        double temperature,
        int topK = 0,
        Random? random = null)
    {
        ArgumentNullException.ThrowIfNull(logits);
        if (logits.Count == 0)
            throw new ArgumentException("At least one logit is required.", nameof(logits));
        if (!double.IsFinite(temperature) || temperature < 0)
            throw new ArgumentOutOfRangeException(nameof(temperature));
        if (topK < 0)
            throw new ArgumentOutOfRangeException(nameof(topK));

        int bestIndex = 0;
        for (int i = 0; i < logits.Count; i++)
        {
            if (!float.IsFinite(logits[i]))
                throw new ArgumentException("Logits must all be finite values.", nameof(logits));
            if (logits[i] > logits[bestIndex])
                bestIndex = i;
        }

        if (temperature == 0)
            return bestIndex;

        int candidateCount = topK == 0 ? logits.Count : Math.Min(topK, logits.Count);
        int[] candidates = Enumerable.Range(0, logits.Count)
            .OrderByDescending(index => logits[index])
            .Take(candidateCount)
            .ToArray();

        double maximum = logits[candidates[0]];
        double[] weights = new double[candidateCount];
        double totalWeight = 0;

        for (int i = 0; i < candidates.Length; i++)
        {
            double weight = Math.Exp((logits[candidates[i]] - maximum) / temperature);
            weights[i] = weight;
            totalWeight += weight;
        }

        double sample = (random ?? Random.Shared).NextDouble() * totalWeight;
        for (int i = 0; i < weights.Length; i++)
        {
            sample -= weights[i];
            if (sample < 0)
                return candidates[i];
        }

        // Floating-point rounding can leave a tiny positive remainder.
        return candidates[^1];
    }
}
