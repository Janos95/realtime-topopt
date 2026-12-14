// Shared by scripted test cases (param) and trace experiments (--set).
#pragma once

#include "topopt/solver.h"

#include <stdexcept>
#include <string>

namespace app {

inline void setSolverParam(topopt::SolverParams& p, const std::string& name, double v) {
  if (name == "volPenalty") p.volPenalty = v;
  else if (name == "gamma") p.gamma = v;
  else if (name == "eps") p.eps = v;
  else if (name == "followLoad") p.followLoad = v != 0;
  else if (name == "loadPad") p.loadPad = int(v);
  else if (name == "surfacePad") p.surfacePad = v != 0;
  else if (name == "nu") p.nu = v;
  else if (name == "emin") p.emin = v;
  else if (name == "e0") p.e0 = v;
  else if (name == "phi0") p.phi0 = v;
  else if (name == "designStep") p.designStep = v;
  else if (name == "moveLimit") p.moveLimit = v;
  else if (name == "softMoveLimit") p.softMoveLimit = v;
  else if (name == "packedVectors") p.packedVectors = v != 0;
  else if (name == "sparse") p.sparse = v != 0;
  else if (name == "sparseRings") p.sparseRings = int(v);
  else if (name == "sparsePhiTol") p.sparsePhiTol = v;
  else if (name == "stateEvery") p.stateEvery = int(v);
  else if (name == "coarseStart") p.coarseStart = int(v);
  else if (name == "quarterStart") p.quarterStart = int(v);
  else if (name == "coarseOnMove") p.coarseOnMove = int(v);
  else if (name == "coarseVoidStrip") p.coarseVoidStrip = v;
  else if (name == "deferShow") p.deferShow = v != 0;
  else throw std::runtime_error("unknown solver parameter " + name);
}

}  // namespace app
