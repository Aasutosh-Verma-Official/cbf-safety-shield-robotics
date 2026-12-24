#ifndef CBF_SHIELD_H
#define CBF_SHIELD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CBF_MAX_OBSTACLES 32
#define CBF_MAX_CONSTRAINTS (9 + CBF_MAX_OBSTACLES)

typedef struct {
    double radius;
    double lookahead;
    double safety_margin;
    double v_min;
    double v_max;
    double omega_max;
    double dt;
} CbfRobotParams;

typedef struct {
    double alpha_obs;
    double alpha_wall;
    double w_v;
    double w_omega;
    double p_slack;
    double swirl_gain;
    double swirl_h_thresh;
    int32_t use_time_varying;
    int32_t max_iter;
} CbfFilterParams;

typedef struct {
    double x_min;
    double x_max;
    double y_min;
    double y_max;
} CbfWorkspaceBounds;

typedef struct {
    double x;
    double y;
    double vx;
    double vy;
    double radius;
} CbfObstacle;

typedef struct {
    double v_safe;
    double omega_safe;
    double slack;
    double h_min;
    double h_obs_min;
    double h_wall_min;
    int32_t intervened;
    int32_t iterations;
    int32_t active_count;
} CbfFilterOutput;

/* Pre-allocated static workspace so cbf_safety_filter uses zero heap memory. */
typedef struct {
    double A[CBF_MAX_CONSTRAINTS][3];
    double b[CBF_MAX_CONSTRAINTS];
} CbfWorkspace;

CbfRobotParams cbf_default_robot_params(void);
CbfFilterParams cbf_default_filter_params(void);

int cbf_safety_filter(
    const double state[3],
    const double u_nom[2],
    const CbfObstacle *obstacles,
    size_t n_obstacles,
    const CbfWorkspaceBounds *bounds,
    const CbfRobotParams *robot,
    const CbfFilterParams *cbf,
    CbfWorkspace *ws,
    CbfFilterOutput *out
);

#ifdef __cplusplus
}
#endif

#endif /* CBF_SHIELD_H */
