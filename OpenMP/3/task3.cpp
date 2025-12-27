#include <iostream>
#include <fstream>
#include <functional>
#include <vector>
#include <omp.h>
#include <iomanip>

double integrate(const std::function<double(double)> &func, double a, double b, long long n) {
    double step = (b - a) / n;
    double result = 0.0;

    #pragma omp parallel for reduction(+:result)
    for (long long i = 0; i < n; ++i) {
        double x = a + (i + 0.5) * step;
        result += func(x);
    }

    return result * step;
}

int main() {
    std::ofstream file("task3_results.csv");
    file << "NumPartitions,NumThreads,Time,Speedup\n";

    double a = -15.0;
    double b = 15.0;

    auto func = [](double x) { return 1.0 / (x * x * x * x + 1.0); };

    std::vector<long long> partitions = {10000000, 100000000, 500000000};
    
    std::vector<int> threads_list = {1, 2, 4, 6, 8, 12, 16, 24};

    std::cout << "Starting Integration experiments...\n";

    for (long long n : partitions) {
        std::cout << "  Partitions: " << n << std::endl;

        omp_set_num_threads(1);
        double startSeq = omp_get_wtime();
        double resSeq = integrate(func, a, b, n);
        double seqTime = omp_get_wtime() - startSeq;

        file << n << ",1," << seqTime << ",1.0\n";

        for (int t : threads_list) {
            if (t == 1) continue;
            omp_set_num_threads(t);

            double startPar = omp_get_wtime();
            double resPar = integrate(func, a, b, n);
            double parTime = omp_get_wtime() - startPar;

            double speedup = seqTime / parTime;
            file << n << "," << t << "," << parTime << "," << speedup << "\n";
        }
    }

    file.close();
    std::cout << "Done! Results saved to task3_results.csv\n";
    return 0;
}