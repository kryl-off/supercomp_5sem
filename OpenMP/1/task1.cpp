#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <limits>
#include <omp.h>
#include <algorithm>
#include <iomanip>

std::vector<int> generateRandomVector(size_t size) {
    std::vector<int> vec(size);
    for (size_t i = 0; i < size; ++i) {
        vec[i] = rand();
    }
    return vec;
}

void findMinMaxSeq(const std::vector<int> &vec, int &minVal, int &maxVal) {
    minVal = std::numeric_limits<int>::max();
    maxVal = std::numeric_limits<int>::min();
    for (int x : vec) {
        if (x < minVal) minVal = x;
        if (x > maxVal) maxVal = x;
    }
}

void findMinMaxReduction(const std::vector<int> &vec, int &minVal, int &maxVal) {
    minVal = std::numeric_limits<int>::max();
    maxVal = std::numeric_limits<int>::min();

    #pragma omp parallel for reduction(min:minVal) reduction(max:maxVal)
    for (size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] < minVal) minVal = vec[i];
        if (vec[i] > maxVal) maxVal = vec[i];
    }
}

void findMinMaxNoReduction(const std::vector<int> &vec, int &minVal, int &maxVal) {
    minVal = std::numeric_limits<int>::max();
    maxVal = std::numeric_limits<int>::min();

    #pragma omp parallel
    {
        int localMin = std::numeric_limits<int>::max();
        int localMax = std::numeric_limits<int>::min();

        #pragma omp for nowait
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i] < localMin) localMin = vec[i];
            if (vec[i] > localMax) localMax = vec[i];
        }

        #pragma omp critical
        {
            if (localMin < minVal) minVal = localMin;
            if (localMax > maxVal) maxVal = localMax;
        }
    }
}

int main() {
    std::ofstream file("task1_results.csv");
    file << "Method,VectorSize,NumThreads,Time,Speedup\n";

    std::vector<size_t> sizes = {10000000, 50000000, 100000000};
    
    std::vector<int> threads_list = {1, 2, 4, 6, 8, 12, 16, 24};

    std::cout << "Running experiments on M3 Pro...\n";

    for (size_t size : sizes) {
        std::cout << "  Vector Size: " << size << std::endl;
        auto vec = generateRandomVector(size);
        int minV, maxV;

        double start = omp_get_wtime();
        findMinMaxSeq(vec, minV, maxV);
        double seqTime = omp_get_wtime() - start;
        
        file << "Sequential," << size << ",1," << seqTime << ",1.0\n";

        for (int t : threads_list) {
            if (t == 1) continue;
            omp_set_num_threads(t);

            start = omp_get_wtime();
            findMinMaxReduction(vec, minV, maxV);
            double timeRed = omp_get_wtime() - start;
            file << "Reduction," << size << "," << t << "," << timeRed << "," << (seqTime/timeRed) << "\n";

            start = omp_get_wtime();
            findMinMaxNoReduction(vec, minV, maxV);
            double timeNoRed = omp_get_wtime() - start;
            file << "NoReduction," << size << "," << t << "," << timeNoRed << "," << (seqTime/timeNoRed) << "\n";
        }
    }

    file.close();
    std::cout << "done\n";
    return 0;
}