/**
 * TypeScript loader of the Semantic Atlas engine (WebAssembly, plain C ABI).
 *
 * The caller provides the module bytes: nothing is fetched, so it works offline, in Web Workers,
 * under a strict CSP (`'wasm-unsafe-eval'`) and in mobile WebViews.
 */
import { type Metrics } from './metrics.js';
export type * from './metrics.js';
import { type CommunityApi } from './communities.js';
export type * from './communities.js';
import { type ProjectionApi } from './projections.js';
export type * from './projections.js';
export interface CsrMatrix {
    /** Number of rows (nodes). */
    n: number;
    /** Row i spans targets[offsets[i] .. offsets[i + 1]). */
    offsets: Uint32Array;
    targets: Uint32Array;
    weights: Float32Array;
}
/** Parameters of the force simulation (see the engine's `physics` module). */
export interface ForceParams {
    /** Rest length of a link. */
    linkDistance: number;
    /** Multiplier of the default link strength 1 / min(degree). */
    linkStrength: number;
    /** Many-body strength: negative repels. */
    charge: number;
    /** Barnes-Hut accuracy; 0 computes every pair exactly. */
    theta: number;
    /** Pull towards the origin. */
    center: number;
    /** Share of the velocity lost at each tick. */
    velocityDecay: number;
    /** Temperature below which the simulation is stable. */
    alphaMin: number;
    /** Ticks to cool from 1 to alphaMin. */
    coolingTicks: number;
    /** Distances below this value are clamped in the many-body force. */
    distanceMin: number;
}
/** A running force simulation, owned by the engine until `dispose()`. */
export interface Simulation {
    readonly n: number;
    /** Runs up to `ticks` ticks (fewer once stable); returns the temperature. */
    step(ticks: number): number;
    alpha(): number;
    isStable(): boolean;
    kineticEnergy(): number;
    /** Copy of the positions. */
    positions(): {
        x: Float32Array;
        y: Float32Array;
    };
    /** Copies the positions into `x` and `y` (length n), without allocating. */
    positionsInto(x: Float32Array, y: Float32Array): void;
    pin(i: number, x: number, y: number): void;
    unpin(i: number): void;
    reheat(alpha: number): void;
    setParams(params: Partial<ForceParams>): void;
    params(): ForceParams;
    /** Moves every node (length n each), for example to a projection. */
    setPositions(x: Float32Array, y: Float32Array): void;
    /** Group of each node, for the cohesion force. */
    setGroups(groups: Uint32Array): void;
    /** Target of each node, for the anchoring force. */
    setAnchors(x: Float32Array, y: Float32Array): void;
    /** Cohesion 0 to 1 (pull to the group's centre), anchoring 0 to 1 (spring to the target, other forces fading), collision radius. */
    setForces(forces: Partial<ExtraForces>): void;
    forces(): ExtraForces;
    dispose(): void;
}
export interface ExtraForces {
    cohesion: number;
    anchor: number;
    collide: number;
}
export interface SimulationOptions {
    /** Multiply each link's stiffness by its weight (for example a similarity). */
    weighted?: boolean;
}
export interface Engine extends Metrics, CommunityApi, ProjectionApi {
    readonly abiVersion: number;
    /** Builds a CSR matrix from (row, column, weight) triplets; duplicates are summed. */
    csrFromTriplets(n: number, rows: Uint32Array, cols: Uint32Array, vals: Float32Array): CsrMatrix;
    transpose(m: CsrMatrix): CsrMatrix;
    /** Undirected version: w(i, j) = w_ij + w_ji, self-loops removed. */
    symmetrize(m: CsrMatrix): CsrMatrix;
    /** First `length` outputs of xoshiro128** seeded with `seed` (low 32 bits). */
    rngSequence(seed: number, length: number): Uint32Array;
    /** Current size of the module's linear memory, in bytes. */
    memoryBytes(): number;
    defaultForceParams(): ForceParams;
    /** Starts a force simulation on the links of `m` (use a symmetric matrix). */
    createSimulation(m: CsrMatrix, params?: Partial<ForceParams>, seed?: number, options?: SimulationOptions): Simulation;
}
export declare function loadEngine(source: BufferSource | WebAssembly.Module): Promise<Engine>;
