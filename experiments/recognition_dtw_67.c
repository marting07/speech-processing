/* Exact weighted DTW for the frozen 15-column MFCC templates. */
#include <math.h>
#include <stdint.h>

void distances(const double *q, int n, const double *refs, const int32_t *lengths,
               int count, double *row, double *out) {
    for (int r = 0; r < count; ++r) {
        const int m = lengths[r];
        row[0] = 0.;
        for (int j = 1; j <= m; ++j) row[j] = INFINITY;
        for (int i = 0; i < n; ++i) {
            double diag = row[0];
            row[0] = INFINITY;
            for (int j = 1; j <= m; ++j) {
                const double *y = refs + 15*(j-1);
                double sum = 0.;
                for (int k = 0; k < 15; ++k) {
                    const double d = q[15*i+k]-y[k];
                    sum += d*d;
                }
                const double cost = sqrt(sum);
                const double axial = (row[j] < row[j-1] ? row[j] : row[j-1]) + cost;
                const double both = diag + 2*cost;
                diag = row[j];
                row[j] = both < axial ? both : axial;
            }
        }
        out[r] = row[m]/(n+m);
        refs += 15*m;
    }
}
