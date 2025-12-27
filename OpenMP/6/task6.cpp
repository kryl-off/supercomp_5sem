#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>
#include <cmath>
#include <string>

using namespace std;

void heavyWork(int i) {
    int workload = (i * i) / 100000;

    if (i % 100 == 0) workload *= 2;

    volatile double result = 0;
    for (int k = 0; k < workload; ++k) {
        result += sin(k * 0.01) + cos(k * 0.01);
    }
}

void writeToCSV(ofstream &file, const string &schedule, int threads,
                int iterations, double time, double speedup) {
    if (file.is_open()) {
        file << schedule << "," << threads << "," << iterations << "," << time
             << "," << speedup << "\n";
    }
}

int main() {
    const int N = 100000;
    
    ofstream file("task6_results.csv");
    file << "Schedule,Threads,Iterations,Time,Speedup\n";
    
    cout << "Starting Schedule experiments (Heavy Load)..." << endl;

    double start_seq = omp_get_wtime();
    for (int i = 0; i < N; ++i) {
        heavyWork(i);
    }
    double seq_time = omp_get_wtime() - start_seq;
    
    writeToCSV(file, "Sequential", 1, N, seq_time, 1.0);
    cout << "  Sequential Time: " << seq_time << "s (Waiting for parallel tests...)" << endl;

    std::vector<int> threadCounts = {2, 4, 8, 12};

    for (int num_threads : threadCounts) {
        omp_set_num_threads(num_threads);

        double start = omp_get_wtime();
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; ++i) {
            heavyWork(i);
        }
        double time = omp_get_wtime() - start;
        writeToCSV(file, "Static", num_threads, N, time, seq_time / time);

        start = omp_get_wtime();
        #pragma omp parallel for schedule(dynamic, 20)
        for (int i = 0; i < N; ++i) {
            heavyWork(i);
        }
        time = omp_get_wtime() - start;
        writeToCSV(file, "Dynamic", num_threads, N, time, seq_time / time);

        start = omp_get_wtime();
        #pragma omp parallel for schedule(guided)
        for (int i = 0; i < N; ++i) {
            heavyWork(i);
        }
        time = omp_get_wtime() - start;
        writeToCSV(file, "Guided", num_threads, N, time, seq_time / time);
    }

    file.close();
    cout << "Done! Saved to task6_results.csv" << endl;
    return 0;
}