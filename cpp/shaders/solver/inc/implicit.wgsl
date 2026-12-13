@group(0) @binding(12) var<storage, read> LOW: array<vec4f>;
fn parent(i: u32) -> vec3f { return LOW[i].xyz; }
#include "solver/inc/prolong.wgsl"
