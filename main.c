/*
 * Menu-driven solver for systems of linear equations  A x = b
 *
 *   1. Gauss Elimination   (partial pivoting + back substitution)
 *   2. Gauss-Jordan        (partial pivoting, reduced row echelon form)
 *   3. LU Decomposition    (Doolittle with partial pivoting, PA = LU)
 *   4. Gauss-Jacobi        (iterative)
 *   5. Gauss-Seidel        (iterative)
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define MAX 10
#define EPS 1e-12

int    n = 0;                 /* number of equations / unknowns          */
double A[MAX][MAX + 1];       /* augmented matrix [A | b]                */



void clearInput(void)
{
    int c;
    while ((c = getchar()) != '\n' && c != EOF)
        ;
}

void readSystem(void)
{
    int i, j;

    do {
        printf("\nEnter number of equations (1-%d): ", MAX);
        if (scanf("%d", &n) != 1) { clearInput(); n = 0; }
    } while (n < 1 || n > MAX);

    printf("Enter the augmented matrix [A | b] row by row\n");
    printf("(each row: %d coefficients followed by the constant term)\n", n);
    for (i = 0; i < n; i++) {
        printf("Row %d: ", i + 1);
        for (j = 0; j <= n; j++) {
            if (scanf("%lf", &A[i][j]) != 1) {
                clearInput();
                printf("Invalid number, try this row again.\n");
                i--;
                break;
            }
        }
    }
}

void printAugmented(double M[][MAX + 1])
{
    int i, j;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++)
            printf("%10.4f ", M[i][j]);
        printf("| %10.4f\n", M[i][n]);
    }
}

void printSolution(const double x[])
{
    int i;
    printf("\nSolution:\n");
    for (i = 0; i < n; i++)
        printf("  x%d = %.6f\n", i + 1, x[i]);
}

void swapRows(double M[][MAX + 1], int r1, int r2)
{
    int j;
    double t;
    for (j = 0; j <= n; j++) {
        t = M[r1][j];
        M[r1][j] = M[r2][j];
        M[r2][j] = t;
    }
}

/* Row index (>= k) with the largest |M[row][k]| */
int findPivot(double M[][MAX + 1], int k)
{
    int i, p = k;
    for (i = k + 1; i < n; i++)
        if (fabs(M[i][k]) > fabs(M[p][k]))
            p = i;
    return p;
}

/* Returns 1 if the matrix is strictly diagonally dominant */
int isDiagonallyDominant(void)
{
    int i, j;
    double sum;
    for (i = 0; i < n; i++) {
        sum = 0.0;
        for (j = 0; j < n; j++)
            if (j != i) sum += fabs(A[i][j]);
        if (fabs(A[i][i]) <= sum)
            return 0;
    }
    return 1;
}


void gaussElimination(void)
{
    double M[MAX][MAX + 1], x[MAX], f, sum;
    int i, j, k, p;

    memcpy(M, A, sizeof(M));
    printf("\n===== GAUSS ELIMINATION =====\n");

    for (k = 0; k < n - 1; k++) {
        p = findPivot(M, k);
        if (fabs(M[p][k]) < EPS) {
            printf("Matrix is singular - no unique solution.\n");
            return;
        }
        if (p != k) swapRows(M, k, p);

        for (i = k + 1; i < n; i++) {
            f = M[i][k] / M[k][k];
            for (j = k; j <= n; j++)
                M[i][j] -= f * M[k][j];
        }
    }
    if (fabs(M[n - 1][n - 1]) < EPS) {
        printf("Matrix is singular - no unique solution.\n");
        return;
    }

    printf("\nUpper triangular form:\n");
    printAugmented(M);

    /* Back substitution */
    for (i = n - 1; i >= 0; i--) {
        sum = M[i][n];
        for (j = i + 1; j < n; j++)
            sum -= M[i][j] * x[j];
        x[i] = sum / M[i][i];
    }
    printSolution(x);
}


void gaussJordan(void)
{
    double M[MAX][MAX + 1], x[MAX], f, pivot;
    int i, j, k, p;

    memcpy(M, A, sizeof(M));
    printf("\n===== GAUSS-JORDAN =====\n");

    for (k = 0; k < n; k++) {
        p = findPivot(M, k);
        if (fabs(M[p][k]) < EPS) {
            printf("Matrix is singular - no unique solution.\n");
            return;
        }
        if (p != k) swapRows(M, k, p);

        /* Normalise pivot row */
        pivot = M[k][k];
        for (j = k; j <= n; j++)
            M[k][j] /= pivot;

        /* Eliminate this column from every other row */
        for (i = 0; i < n; i++) {
            if (i == k) continue;
            f = M[i][k];
            for (j = k; j <= n; j++)
                M[i][j] -= f * M[k][j];
        }
    }

    printf("\nReduced (identity) form:\n");
    printAugmented(M);

    for (i = 0; i < n; i++)
        x[i] = M[i][n];
    printSolution(x);
}


void luDecomposition(void)
{
    double L[MAX][MAX] = {{0}}, U[MAX][MAX], b[MAX], y[MAX], x[MAX];
    double f, t, sum;
    int i, j, k, p;

    printf("\n===== LU DECOMPOSITION =====\n");

    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++)
            U[i][j] = A[i][j];
        b[i] = A[i][n];
    }

    for (k = 0; k < n; k++) {
        /* Partial pivoting */
        p = k;
        for (i = k + 1; i < n; i++)
            if (fabs(U[i][k]) > fabs(U[p][k])) p = i;

        if (fabs(U[p][k]) < EPS) {
            printf("Matrix is singular - no unique solution.\n");
            return;
        }
        if (p != k) {
            for (j = 0; j < n; j++) {
                t = U[k][j]; U[k][j] = U[p][j]; U[p][j] = t;
            }
            for (j = 0; j < k; j++) {          /* swap computed part of L */
                t = L[k][j]; L[k][j] = L[p][j]; L[p][j] = t;
            }
            t = b[k]; b[k] = b[p]; b[p] = t;   /* apply same swap to b    */
        }

        for (i = k + 1; i < n; i++) {
            f = U[i][k] / U[k][k];
            L[i][k] = f;
            for (j = k; j < n; j++)
                U[i][j] -= f * U[k][j];
            U[i][k] = 0.0;
        }
    }
    for (i = 0; i < n; i++)
        L[i][i] = 1.0;

    printf("\nL matrix:\n");
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) printf("%10.4f ", L[i][j]);
        printf("\n");
    }
    printf("\nU matrix:\n");
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) printf("%10.4f ", U[i][j]);
        printf("\n");
    }

    /* Forward substitution: L y = b */
    for (i = 0; i < n; i++) {
        sum = b[i];
        for (j = 0; j < i; j++)
            sum -= L[i][j] * y[j];
        y[i] = sum;
    }
    /* Back substitution: U x = y */
    for (i = n - 1; i >= 0; i--) {
        sum = y[i];
        for (j = i + 1; j < n; j++)
            sum -= U[i][j] * x[j];
        x[i] = sum / U[i][i];
    }
    printSolution(x);
}


int readIterativeParams(double *tol, int *maxIter)
{
    int i;

    for (i = 0; i < n; i++)
        if (fabs(A[i][i]) < EPS) {
            printf("Zero on the diagonal (row %d). Rearrange the equations "
                   "and re-enter the system.\n", i + 1);
            return 0;
        }

    if (!isDiagonallyDominant())
        printf("\nWarning: matrix is not strictly diagonally dominant; "
               "the method may not converge.\n");

    printf("Enter tolerance (e.g. 0.0001): ");
    if (scanf("%lf", tol) != 1 || *tol <= 0) { clearInput(); *tol = 1e-4; }
    printf("Enter maximum iterations (e.g. 50): ");
    if (scanf("%d", maxIter) != 1 || *maxIter <= 0) { clearInput(); *maxIter = 50; }
    return 1;
}

void printIterHeader(void)
{
    int i;
    printf("\n%5s", "Iter");
    for (i = 0; i < n; i++) printf("%13s%d", "x", i + 1);
    printf("%14s\n", "Max error");
}


void gaussJacobi(void)
{
    double x[MAX] = {0}, xn[MAX], sum, err, tol;
    int i, j, iter, maxIter, converged = 0;

    printf("\n===== GAUSS-JACOBI =====\n");
    if (!readIterativeParams(&tol, &maxIter)) return;

    printIterHeader();
    for (iter = 1; iter <= maxIter; iter++) {
        err = 0.0;
        for (i = 0; i < n; i++) {
            sum = A[i][n];
            for (j = 0; j < n; j++)
                if (j != i) sum -= A[i][j] * x[j];   /* uses OLD values */
            xn[i] = sum / A[i][i];
            if (fabs(xn[i] - x[i]) > err) err = fabs(xn[i] - x[i]);
        }
        for (i = 0; i < n; i++) x[i] = xn[i];

        printf("%5d", iter);
        for (i = 0; i < n; i++) printf("%14.6f", x[i]);
        printf("%14.6f\n", err);

        if (err < tol) { converged = 1; break; }
    }

    if (converged)
        printf("\nConverged in %d iterations.\n", iter);
    else
        printf("\nDid not converge within %d iterations.\n", maxIter);
    printSolution(x);
}


void gaussSeidel(void)
{
    double x[MAX] = {0}, sum, xnew, err, tol;
    int i, j, iter, maxIter, converged = 0;

    printf("\n===== GAUSS-SEIDEL =====\n");
    if (!readIterativeParams(&tol, &maxIter)) return;

    printIterHeader();
    for (iter = 1; iter <= maxIter; iter++) {
        err = 0.0;
        for (i = 0; i < n; i++) {
            sum = A[i][n];
            for (j = 0; j < n; j++)
                if (j != i) sum -= A[i][j] * x[j];   /* uses LATEST values */
            xnew = sum / A[i][i];
            if (fabs(xnew - x[i]) > err) err = fabs(xnew - x[i]);
            x[i] = xnew;
        }

        printf("%5d", iter);
        for (i = 0; i < n; i++) printf("%14.6f", x[i]);
        printf("%14.6f\n", err);

        if (err < tol) { converged = 1; break; }
    }

    if (converged)
        printf("\nConverged in %d iterations.\n", iter);
    else
        printf("\nDid not converge within %d iterations.\n", maxIter);
    printSolution(x);
}


int main(void)
{
    int choice;

    printf("=== System of Linear Equations Solver ===\n");
    readSystem();

    do {
        printf("\n---------------- MENU ----------------\n");
        printf(" 1. Gauss Elimination\n");
        printf(" 2. Gauss-Jordan\n");
        printf(" 3. LU Decomposition\n");
        printf(" 4. Gauss-Jacobi\n");
        printf(" 5. Gauss-Seidel\n");
        printf(" 6. Enter a new system\n");
        printf(" 0. Exit\n");
        printf("--------------------------------------\n");
        printf("Enter your choice: ");

        if (scanf("%d", &choice) != 1) {
            clearInput();
            choice = -1;
        }

        switch (choice) {
            case 1: gaussElimination(); break;
            case 2: gaussJordan();      break;
            case 3: luDecomposition();  break;
            case 4: gaussJacobi();      break;
            case 5: gaussSeidel();      break;
            case 6: readSystem();       break;
            case 0: printf("\nGoodbye!\n"); break;
            default: printf("\nInvalid choice, please select 0-6.\n");
        }
    } while (choice != 0);

    return 0;
}
