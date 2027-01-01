namespace SpawnDev.ILGPU.ML.Preprocessing;

/// <summary>
/// Holds a model to a form while it writes: a JSON schema, a grammar, a list of allowed answers (<see cref="GenerationConfig.Constraint"/>).
/// <para>
/// A token is drawn as always, on the device. Only one that does not fit costs something: its row of logits is read, <see cref="LeaveOut"/> takes out what does not fit, and the token is drawn again on the host.
/// The repetition and presence penalties come before that, temperature, top-k, top-p and min-p after it. Greedy answers are those of a model whose unfitting tokens are left out at every step. Sampled answers keep the
/// model's proportions between the fitting tokens; exactly so without top-k, top-p and min-p, which cut before the first draw and again behind <see cref="LeaveOut"/> before the second.
/// </para>
/// <para>One object serves ONE answer, and is called from one thread at a time. <see cref="Add"/> comes before the text of that token is handed out; with drafts a whole round is added before the first of its texts. Drafted tokens are never shown to it, only those that were drawn, so nothing it was given is taken back.</para>
/// </summary>
public abstract class TokenConstraint
{
    /// <summary>
    /// Whether <paramref name="token"/> may come next. An end token (the model's own, or one of the caller's stop tokens) fits when the answer may end here. A token that has no text
    /// (<see cref="SentencePieceTokenizer.TokenToBytes"/> is empty) and does not end the answer should never fit: a model can write such tokens for ever.
    /// </summary>
    public abstract bool Fits(int token);

    /// <summary><paramref name="token"/>, which fits, was written. Also called with the token that ends the answer; never with one drawn past <see cref="GenerationConfig.MaxNewTokens"/>.</summary>
    public abstract void Add(int token);

    /// <summary>Sets the logit of every token that does not fit to minus infinity. At least one must be left: an answer that cannot go on ends with an exception, this method's own or an <see cref="InvalidOperationException"/>.</summary>
    /// <param name="logits">One number for each token of the vocabulary.</param>
    public abstract void LeaveOut(Span<float> logits);

    /// <summary><see cref="LeaveOut"/>, and the check that something is left to draw from.</summary>
    internal void LeaveOutOf(float[] row)
    {
        LeaveOut(row);
        foreach (float l in row) if (l > float.NegativeInfinity) return;
        throw new InvalidOperationException($"{GetType().Name}: no token fits here, so the answer cannot go on");
    }
}
