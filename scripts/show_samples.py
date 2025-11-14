import os
import sys
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Add the project root directory to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(project_root)

from src.utils.sample_display import DatasetSampler

def main():
    # Set up paths
    train_dir = os.path.join(project_root, 'data', 'processed', 'train')
    test_dir = os.path.join(project_root, 'data', 'processed', 'test')
    labels_file = os.path.join(project_root, 'data', 'trainLabels.csv')
    
    # Create samplers for both training and testing sets
    train_sampler = DatasetSampler(train_dir, labels_file)
    test_sampler = DatasetSampler(test_dir, labels_file)
    
    print('Displaying training samples...')
    train_sampler.display_samples()
    
    print('\nDisplaying testing samples...')
    test_sampler.display_samples()
    
    print('\nSampling process completed. Check the displayed figures for visual results.')

if __name__ == '__main__':
    main()