#include <fstream>
#include <iostream>
#include <omp.h>
#include <vector>
#include <string>
#include <random>

using namespace std;

void writeToCSV(ofstream &file, const string &type, int threads, 
                int array_size, double total_time, double speedup) {
    if (file.is_open()) {
        file << type << "," << threads << "," << array_size << "," 
             << total_time << "," << speedup << "\n";
    }
}

int main() {
    const int N_LARGE = 100000000;
    const int N_SMALL = 1000000;

    omp_lock_t lock;
    omp_init_lock(&lock);

    ofstream file("task7_results.csv");
    file << "Type,Threads,ArraySize,Time,Speedup\n";

    cout << "Generating random data..." << endl;
    vector<int> arr(N_LARGE);
    for(int i=0; i<N_LARGE; ++i) arr[i] = rand() % 10;

    cout << "Starting experiments..." << endl;

    double start = omp_get_wtime();
    volatile long long sum_seq_small = 0;
    for (int i = 0; i < N_SMALL; ++i) sum_seq_small += arr[i];
    double time_seq_small = omp_get_wtime() - start;
    writeToCSV(file, "Sequential_Small", 1, N_SMALL, time_seq_small, 1.0);

    start = omp_get_wtime();
    volatile long long sum_seq_large = 0;
    for (int i = 0; i < N_LARGE; ++i) sum_seq_large += arr[i];
    double time_seq_large = omp_get_wtime() - start;
    writeToCSV(file, "Sequential_Large", 1, N_LARGE, time_seq_large, 1.0);
    
    cout << "  Seq Small: " << time_seq_small << "s, Seq Large: " << time_seq_large << "s" << endl;

    vector<int> threadCounts = {2, 4, 8};

    for (int t : threadCounts) {
        omp_set_num_threads(t);

        start = omp_get_wtime();
        volatile long long sum_atomic = 0;
        #pragma omp parallel for
        for (int i = 0; i < N_SMALL; ++i) {
            #pragma omp atomic
            sum_atomic += arr[i];
        }
        double time = omp_get_wtime() - start;
        writeToCSV(file, "Atomic", t, N_SMALL, time, time_seq_small / time);
        cout << "  Atomic (" << t << "): " << time << "s" << endl;

        start = omp_get_wtime();
        volatile long long sum_crit = 0;
        #pragma omp parallel for
        for (int i = 0; i < N_SMALL; ++i) {
            #pragma omp critical
            sum_crit += arr[i];
        }
        time = omp_get_wtime() - start;
        writeToCSV(file, "Critical", t, N_SMALL, time, time_seq_small / time);
        cout << "  Critical (" << t << "): " << time << "s" << endl;

        start = omp_get_wtime();
        volatile long long sum_lock = 0;
        #pragma omp parallel for
        for (int i = 0; i < N_SMALL; ++i) {
            omp_set_lock(&lock);
            sum_lock += arr[i];
            omp_unset_lock(&lock);
        }
        time = omp_get_wtime() - start;
        writeToCSV(file, "Locks", t, N_SMALL, time, time_seq_small / time);
        cout << "  Locks (" << t << "): " << time << "s" << endl;

        start = omp_get_wtime();
        long long sum_red = 0;
        #pragma omp parallel for reduction(+:sum_red)
        for (int i = 0; i < N_LARGE; ++i) {
            sum_red += arr[i];
        }
        time = omp_get_wtime() - start;
        writeToCSV(file, "Reduction", t, N_LARGE, time, time_seq_large / time);
        cout << "  Reduction (" << t << "): " << time << "s" << endl;
    }

    omp_destroy_lock(&lock);
    file.close();
    cout << "Done." << endl;
    return 0;
}