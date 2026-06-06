import re

def parse_feature(name):
    ops = re.findall(r'([A-Za-z0-9_]+)\(', name)
    return ops

print(parse_feature('Divide(Divide(Add(Add(NumberOfTimes90DaysLate;NumberOfOpenCreditLinesAndLoans);RevolvingUtilizationOfUnsecuredLines);NumberOfTimes90DaysLate);DebtRatio)'))
print(parse_feature('GBTAvg(Discretizer(Add(GBTStdev(Discretizer(NumberOfOpenCreditLinesAndLoans))_NumberOfOpenCreditLinesAndLoans);RevolvingUtilizationOfUnsecuredLines)))_RevolvingUtilizationOfUnsecuredLines)'))
