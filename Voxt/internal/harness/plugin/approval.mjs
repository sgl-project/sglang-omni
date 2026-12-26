// An SDK prompt can outlive the turn. Release the action on cancellation
// even if the prompt never answers, and ignore a late approval.
export function approval(ctx, scopeTarget, { agent, callId }, signal, toolName) {
    return async reason => {
        signal.throwIfAborted();
        let cancel;
        const interrupted = new Promise(resolve => { cancel = resolve; });
        signal.addEventListener('abort', cancel, { once: true });
        try {
            const request = ctx.waterfall(
                scopeTarget(agent, agent),
                'approval/request',
                { agent, signal, toolName, callId, reason },
                () => Promise.resolve('unavailable'),
            );
            const decision = await Promise.race([request, interrupted]);
            signal.throwIfAborted();
            return decision === 'allowed-once';
        } finally {
            signal.removeEventListener('abort', cancel);
        }
    };
}
