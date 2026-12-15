// Batch the serial SDK's clipped PD update while keeping a separate MuJoCo state per robot.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

extern "C" int pm01_step(const mjModel* m, mjData** states, int n, int threads, int ticks,
                        const int* ids, const double* drive, const int* regions, int base,
                        int floor_geom, double weight, const double* actions, const int* contact_groups, float* obs) {
  constexpr int joints = 24;
  const bool pyramid = mj_isPyramidal(m);
  int invalid = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(| : invalid)
  for (int i = 0; i < n; ++i) {
    mjData* d = states[i];
    const int columns = contact_groups ? 95 : 90;
    float* out = obs + columns * i;
    const double* action = actions + i * joints;
    const double start_time = d->time;
    for (int s = 0; s < ticks; ++s) {
      for (int k = 0; k < joints; ++k) {
        const int a = ids[48 + k];
        const double target = drive[k] + drive[24 + k] * action[k];
        const double torque = drive[48 + k] * (target - d->qpos[ids[k]])
                              - drive[72 + k] * d->qvel[ids[24 + k]];
        d->ctrl[a] = std::clamp(torque, m->actuator_ctrlrange[2*a], m->actuator_ctrlrange[2*a+1]);
      }
      mj_step(m, d);
    }
    if (ticks) mj_forward(m,d);
    if (std::abs(d->time - (start_time + ticks*m->opt.timestep)) > 1e-9 ||
        d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number ||
        d->warning[mjWARN_BADQACC].number || d->warning[mjWARN_BADCTRL].number)
      invalid |= 1;
    for (int k = 0; k < joints; ++k) {
      out[k] = d->qpos[ids[k]] - drive[k];
      out[24+k] = d->qvel[ids[24+k]] / 8.;
      out[48+k] = drive[24+k] * action[k];
    }
    for (int k=0; k<3; ++k) {
      out[72+k]=d->xmat[9*base+6+k];
      out[75+k]=d->qvel[3+k]/5.;
    }
    out[78]=d->xpos[3*base+2];
    out[79]=d->qvel[2];
    std::fill(out+80,out+85,0.f);
    double vertical_load[5]{};
    bool foot=false, other=false;
    for (int j=0; j<d->ncon; ++j) {
      const mjContact& c=d->contact[j];
      const int g1=c.geom[0], g2=c.geom[1];
      // A flex contact has a negative geom ID. This policy maps rigid links only.
      if (g1<0 || g1>=m->ngeom || g2<0 || g2>=m->ngeom) {
        std::fprintf(stderr, "SDK env %d contact %d: invalid rigid geom IDs %d %d\n", i,j,g1,g2);
        invalid |= 2;
        break;
      }
      const bool ground = c.dist<=0 && (g1==floor_geom || g2==floor_geom);
      int group=-1;
      if (ground) {
        const int g = g1==floor_geom ? g2 : g1;
        group=regions[m->geom_bodyid[g]];
        if (group==4) foot=true;
        else other=true;
      }
      const int a=contact_groups ? contact_groups[g1] : -1;
      const int b=contact_groups ? contact_groups[g2] : -1;
      if ((!ground && a==b) || c.efc_address<0) continue;
      const int dim=c.dim;
      const int rows=pyramid && dim>1 ? 2*(dim-1) : dim;
      if ((dim!=1 && dim!=3 && dim!=4 && dim!=6) || !d->efc_force ||
          c.efc_address>d->nefc-rows) {
        std::fprintf(stderr, "SDK env %d contact %d: dim %d, constraint %d of %d\n",
                     i,j,dim,c.efc_address,static_cast<int>(d->nefc));
        invalid |= 2;
        break;
      }
      mjtNum wrench[6];
      mj_contactForce(m,d,j,wrench);
      const double vertical=wrench[0]*c.frame[2];
      if (a!=b) {
        if (a>=0) vertical_load[a]-=vertical;
        if (b>=0) vertical_load[b]+=vertical;
      }
      if (ground) out[80+group]+=std::max(0.,wrench[0])*std::abs(c.frame[2])/weight;
    }
    if (contact_groups)
      for (int k=0;k<5;++k) out[90+k]=vertical_load[k]/weight;
    out[85]=foot && !other;
    out[86]=std::hypot(d->qvel[0],d->qvel[1]);
    for (int k=0;k<3;++k)
      out[87+k]=d->qvel[0]*d->xmat[9*base+k] + d->qvel[1]*d->xmat[9*base+3+k];
    for (int k=0;k<columns;++k) if (!std::isfinite(out[k])) invalid |= 1;
  }
  return invalid;
}
