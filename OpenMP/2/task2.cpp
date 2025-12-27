#include <iostream>
#include <fstream>
#include <vector>
#include <random>
#include <omp.h>
#include <iomanip>

std::vector<int> generateRandomVector(size_t size) {
    std::vector<int> vec(size);
    for (size_t i = 0; i < size; ++i) {
        vec[i] = rand() % 100;
    }
    return vec;
}

long long dotProductSeq(const std::vector<int> &vec1, const std::vector<int> &vec2) {
    long long result = 0;
    for (size_t i = 0; i < vec1.size(); ++i) {
        result += (long long)vec1[i] * vec2[i];
    }
    return result;
}

long long dotProductParallel(const std::vector<int> &vec1, const std::vector<int> &vec2) {
    long long result = 0;
    
    #pragma omp parallel for reduction(+:result)
    for (size_t i = 0; i < vec1.size(); ++i) {
        result += (long long)vec1[i] * vec2[i];
    }
    return result;
}

int main() {
    std::ofstream file("task2_results.csv");
    file << "VectorSize,NumThreads,Time,Speedup\n";

    std::vector<size_t> sizes = {10000000, 50000000, 100000000};
    
    std::vector<int> threads_list = {1, 2, 4, 6, 8, 12, 16, 24};

    std::cout << "Starting Scalar Product experiments...\n";

    for (size_t size : sizes) {
        std::cout << "  Processing size: " << size << std::endl;
        std::vector<int> vec1 = generateRandomVector(size);
        std::vector<int> vec2 = generateRandomVector(size);

        double start = omp_get_wtime();
        volatile long long resSeq = dotProductSeq(vec1, vec2);
        double seqTime = omp_get_wtime() - start;
        
        file << size << ",1," << seqTime << ",1.0\n";

        for (int t : threads_list) {
            if (t == 1) continue;
            omp_set_num_threads(t);

            double startPar = omp_get_wtime();
            volatile long long resPar = dotProductParallel(vec1, vec2);
            double parTime = omp_get_wtime() - startPar;

            if (resSeq != resPar) {
                std::cerr << "Error: Results do not match!" << std::endl;
            }

            double speedup = seqTime / parTime;
            file << size << "," << t << "," << parTime << "," << speedup << "\n";
        }
    }

    file.close();
    std::cout << "Done! Results saved to task2_results.csv\n";
    return 0;
}