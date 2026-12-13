struct Grid {
  nex: u32, ney: u32, nez: u32, nx: u32,
  ny: u32, nz: u32, stride: u32, plane: u32,
};
@group(0) @binding(0) var<uniform> P: Grid;
