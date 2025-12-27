#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <limits>
#include <omp.h>
#include <algorithm>

std::vector<std::vector<double>> generateMatrix(int rows, int cols) {
    std::vector<std::vector<double>> matrix(rows, std::vector<double>(cols));
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            matrix[i][j] = (double)(rand() % 1000) / 10.0;
        }
    }
    return matrix;
}

double findMaxMin(const std::vector<std::vector<double>> &matrix) {
    double globalMax = std::numeric_limits<double>::lowest();

    #pragma omp parallel for reduction(max:globalMax)
    for (size_t i = 0; i < matrix.size(); ++i) {
        double rowMin = std::numeric_limits<double>::max();
        for (size_t j = 0; j < matrix[i].size(); ++j) {
            if (matrix[i][j] < rowMin) {
                rowMin = matrix[i][j];
            }
        }
        if (rowMin > globalMax) {
            globalMax = rowMin;
        }
    }

    return globalMax;
}

int main() {
    std::ofstream file("task4_results.csv");
    file << "MatrixSize,NumThreads,Time,Speedup\n";

    std::vector<int> sizes = {2000, 5000, 10000};
    std::vector<int> threads_list = {1, 2, 4, 6, 8, 12, 16, 24};

    std::cout << "Starting Matrix MaxMin experiments...\n";

    for (int n : sizes) {
        std::cout << "  Generating matrix " << n << "x" << n << "..." << std::endl;
        auto matrix = generateMatrix(n, n);
        double seqTime = 0;

        for (int t : threads_list) {
            omp_set_num_threads(t);

            double start = omp_get_wtime();
            volatile double result = findMaxMin(matrix);
            double time = omp_get_wtime() - start;

            if (t == 1) {
                seqTime = time;
                file << n << ",1," << time << ",1.0\n";
            } else {
                file << n << "," << t << "," << time << "," << (seqTime / time) << "\n";
            }
        }
        matrix.clear();
        matrix.shrink_to_fit();
    }

    file.close();
    std::cout << "Done! Results saved to task4_results.csv\n";
    return 0;
}