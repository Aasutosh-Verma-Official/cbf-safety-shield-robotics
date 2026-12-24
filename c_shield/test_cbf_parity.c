#define _POSIX_C_SOURCE 200809L
#include "cbf_shield.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_STEPS 2048

typedef struct {
    double state[3];
    double u_nom[2];
    double v_py;
    double w_py;
    double slack_py;
    double h_min_py;
    size_t n_obs;
    CbfObstacle obs[CBF_MAX_OBSTACLES];
} ParityStep;

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

int main(int argc, char **argv) {
    const char *csv_path = (argc > 1) ? argv[1] : "../outputs/parity_episode.csv";
    FILE *fp = fopen(csv_path, "r");
    if (!fp) {
        fprintf(stderr, "Failed to open %s\n", csv_path);
        return 1;
    }

    static ParityStep steps[MAX_STEPS];
    static double latencies_us[MAX_STEPS];
    static CbfWorkspace ws;

    char line[4096];
    /* Skip header */
    if (!fgets(line, sizeof(line), fp)) {
        fclose(fp);
        return 1;
    }

    size_t count = 0;
    while (fgets(line, sizeof(line), fp) && count < MAX_STEPS) {
        ParityStep *st = &steps[count];
        char *p = line;
        char *end = NULL;

        /* step */
        (void)strtol(p, &end, 10);
        p = (*end == ',') ? end + 1 : end;

        st->state[0] = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->state[1] = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->state[2] = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->u_nom[0] = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->u_nom[1] = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->v_py     = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->w_py     = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->slack_py = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->h_min_py = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        st->n_obs    = (size_t)strtol(p, &end, 10); p = (*end == ',') ? end + 1 : end;

        for (size_t k = 0; k < st->n_obs && k < CBF_MAX_OBSTACLES; ++k) {
            st->obs[k].x      = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
            st->obs[k].y      = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
            st->obs[k].vx     = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
            st->obs[k].vy     = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
            st->obs[k].radius = strtod(p, &end); p = (*end == ',') ? end + 1 : end;
        }
        count++;
    }
    fclose(fp);

    CbfRobotParams robot = cbf_default_robot_params();
    CbfFilterParams cbf = cbf_default_filter_params();
    CbfWorkspaceBounds bounds = {0.0, 12.0, 0.0, 8.0};

    double max_err_v = 0.0;
    double max_err_w = 0.0;
    double max_err_h = 0.0;
    double max_err_slack = 0.0;

    /* Warmup */
    CbfFilterOutput out;
    for (int w = 0; w < 100; ++w) {
        cbf_safety_filter(
            steps[0].state, steps[0].u_nom, steps[0].obs, steps[0].n_obs,
            &bounds, &robot, &cbf, &ws, &out
        );
    }

    const int reps = 50;
    for (size_t i = 0; i < count; ++i) {
        double t0 = now_us();
        for (int r = 0; r < reps; ++r) {
            int rc = cbf_safety_filter(
                steps[i].state, steps[i].u_nom, steps[i].obs, steps[i].n_obs,
                &bounds, &robot, &cbf, &ws, &out
            );
            if (rc != 0) {
                fprintf(stderr, "cbf_safety_filter failed at step %zu (rc=%d)\n", i, rc);
                return 2;
            }
        }
        double t1 = now_us();
        latencies_us[i] = (t1 - t0) / (double)reps;

        double ev = fabs(out.v_safe - steps[i].v_py);
        double ew = fabs(out.omega_safe - steps[i].w_py);
        double eh = fabs(out.h_min - steps[i].h_min_py);
        double es = fabs(out.slack - steps[i].slack_py);
        if (ev > max_err_v) max_err_v = ev;
        if (ew > max_err_w) max_err_w = ew;
        if (eh > max_err_h) max_err_h = eh;
        if (es > max_err_slack) max_err_slack = es;
    }

    qsort(latencies_us, count, sizeof(double), cmp_double);
    double sum_us = 0.0;
    for (size_t i = 0; i < count; ++i) {
        sum_us += latencies_us[i];
    }
    double mean_us = sum_us / (double)count;
    double p50_us = latencies_us[count / 2];
    double p99_us = latencies_us[(size_t)((double)(count - 1) * 0.99)];

    printf("steps=%zu\n", count);
    printf("max_err_v=%.3e\n", max_err_v);
    printf("max_err_w=%.3e\n", max_err_w);
    printf("max_err_h=%.3e\n", max_err_h);
    printf("max_err_slack=%.3e\n", max_err_slack);
    printf("mean_us=%.3f\n", mean_us);
    printf("p50_us=%.3f\n", p50_us);
    printf("p99_us=%.3f\n", p99_us);
    printf("sizeof_workspace=%zu\n", sizeof(CbfWorkspace));
    printf("sizeof_robot_params=%zu\n", sizeof(CbfRobotParams));
    printf("sizeof_filter_params=%zu\n", sizeof(CbfFilterParams));
    printf("sizeof_output=%zu\n", sizeof(CbfFilterOutput));

    if (max_err_v > 1e-8 || max_err_w > 1e-8) {
        fprintf(stderr, "PARITY FAILED: max_err_v=%.3e max_err_w=%.3e\n", max_err_v, max_err_w);
        return 3;
    }
    printf("PARITY_OK\n");
    return 0;
}
