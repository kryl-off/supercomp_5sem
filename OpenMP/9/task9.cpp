#include <iostream>
#include <fstream>
#include <vector>
#include <omp.h>
#include <algorithm>
#include <limits>
#include <iomanip>

using namespace std;

vector<vector<double>> matrix;
int ROWS = 4000;
int COLS = 4000;

void generateMatrix() {
    matrix.resize(ROWS, vector<double>(COLS));
    for (int i = 0; i < ROWS; ++i) {
        for (int j = 0; j < COLS; ++j) {
            matrix[i][j] = (double)(i + j) * 0.1;
        }
    }
}

double solveOuter(int total_threads) {
    omp_set_nested(0);
    omp_set_num_threads(total_threads);

    double globalMax = -1.0;
    double start = omp_get_wtime();

    #pragma omp parallel for reduction(max:globalMax)
    for (int i = 0; i < ROWS; ++i) {
        double rowMin = numeric_limits<double>::max();
        for (int j = 0; j < COLS; ++j) {
            if (matrix[i][j] < rowMin) rowMin = matrix[i][j];
        }
        if (rowMin > globalMax) globalMax = rowMin;
    }
    return omp_get_wtime() - start;
}

double solveNested(int outer_threads, int inner_threads) {
    omp_set_nested(1);
    omp_set_max_active_levels(2);

    omp_set_num_threads(outer_threads);

    double globalMax = -1.0;
    double start = omp_get_wtime();

    #pragma omp parallel for num_threads(outer_threads) reduction(max:globalMax)
    for (int i = 0; i < ROWS; ++i) {
        
        double rowMin = numeric_limits<double>::max();
        
        #pragma omp parallel for num_threads(inner_threads) reduction(min:rowMin)
        for (int j = 0; j < COLS; ++j) {
            if (matrix[i][j] < rowMin) rowMin = matrix[i][j];
        }

        if (rowMin > globalMax) globalMax = rowMin;
    }
    return omp_get_wtime() - start;
}

void writeToCSV(ofstream &file, string method, int total_threads, string config, double time) {
    file << method << "," << total_threads << "," << config << "," << time << "\n";
    cout << setw(10) << method << " | " << setw(5) << total_threads << " | " 
         << setw(10) << config << " | " << time << "s" << endl;
}

int main() {
    ofstream file("task9_results.csv");
    file << "Method,TotalThreads,Config,Time\n";

    generateMatrix();

    cout << "--- System Check ---\n";
    cout << "Nested Parallelism Supported: " << omp_get_nested() << endl;
    cout << "Max Active Levels: " << omp_get_max_active_levels() << endl;
    cout << "--------------------\n";

    {
        double t1 = solveOuter(4);
        writeToCSV(file, "Outer", 4, "4x1", t1);

        double t2 = solveNested(2, 2);
        writeToCSV(file, "Nested", 4, "2x2", t2);
    }

    {
        double t1 = solveOuter(6);
        writeToCSV(file, "Outer", 6, "6x1", t1);

        double t2 = solveNested(2, 3);
        writeToCSV(file, "Nested", 6, "2x3", t2);
        
        double t3 = solveNested(3, 2);
        writeToCSV(file, "Nested", 6, "3x2", t3);
    }
    
    {
        double t1 = solveOuter(8);
        writeToCSV(file, "Outer", 8, "8x1", t1);
        
        double t2 = solveNested(2, 4);
        writeToCSV(file, "Nested", 8, "2x4", t2);
        
        double t3 = solveNested(4, 2);
        writeToCSV(file, "Nested", 8, "4x2", t3);
    }

    file.close();
    return 0;
}