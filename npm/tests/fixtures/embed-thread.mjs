// A kernel thread of embed-mt.wasm in a Node worker (tests): says it started, then runs forever.
import { parentPort } from 'node:worker_threads';
import { runEmbedThread } from '../../src/embed.ts';

parentPort.once('message', (message) => {
	parentPort.postMessage('started');
	runEmbedThread(message);
});
