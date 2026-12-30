export const callKey = (agent, call) => agent + ' ' + call;

const declined = 'The user declined this step. Do not repeat it or reach it another way. Continue without it, or say what is missing.';

// Asks the app for one step: with what was seen of it, or with a plain reason. The answer says why not, for the model.
// An SDK prompt can outlive the turn. Release the action on cancellation
// even if the prompt never answers, and ignore a late approval.
export function approval(ctx, scopeTarget, { agent, callId }, signal, toolName, turn = {}) {
    return async facts => {
        signal.throwIfAborted();
        let cancel;
        const interrupted = new Promise(resolve => { cancel = resolve; });
        signal.addEventListener('abort', cancel, { once: true });
        const key = callKey(agent.id, callId);
        try {
            const reason = typeof facts === 'string' ? facts : 'voxt-facts:' + JSON.stringify(facts);
            const request = ctx.waterfall(
                scopeTarget(agent, agent),
                'approval/request',
                { agent, signal, toolName, callId, reason },
                () => Promise.resolve('unavailable'),
            );
            const decision = await Promise.race([request, interrupted]);
            signal.throwIfAborted();
            const ok = decision === 'allowed-once';
            return { ok, why: ok ? '' : turn.whys?.get(key) ?? declined };
        } finally {
            turn.whys?.delete(key);
            signal.removeEventListener('abort', cancel);
        }
    };
}
